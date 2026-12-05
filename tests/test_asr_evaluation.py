"""Offline tests for asr_evaluation.evaluate_asr. No datasets or models are downloaded or loaded."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from asr_evaluation import evaluate_asr as ev

SR = ev.SAMPLE_RATE
REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- fixtures
def _wav(path: Path, n: int = 1600, sr: int = SR, channels: int = 1, subtype: str = "PCM_16",
         value: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.full(n, value, dtype=np.float32) if value is not None else \
        (0.1 * np.sin(np.arange(n) / 8)).astype(np.float32)
    if channels > 1:
        x = np.stack([x] * channels, axis=1)
    sf.write(str(path), x, sr, subtype=subtype)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A miniature data/ tree in the teammates' layout: 2 dev utterances and 1 test utterance."""
    utts = {"dev": [("1-10-0001", "1", "HELLO WORLD"), ("2-20-0002", "2", "I'M TWENTY FIVE")],
            "test": [("3-30-0003", "3", "THE CAT SAT")]}
    mix_rows, den_rows = [], []
    for split, items in utts.items():
        for utt, spk, text in items:
            clean = f"data/raw/LibriSpeech/{split}-clean/{spk}/x/{utt}.flac"
            _wav(tmp_path / clean.replace(".flac", ".wav"))
            clean = clean.replace(".flac", ".wav")
            den_rows.append({"split": split, "utt_id": utt, "audio_type": "clean", "noise_type": None, "snr_db": None,
                                 "input": clean, "output": f"data/denoised/clean/{split}/{utt}.wav"})
            for nt in ev.NOISE_TYPES:
                for snr in ev.SNRS_DB:
                    noisy = f"data/prepared/mixtures/{split}/{nt}/snr{snr}/{utt}.wav"
                    den = f"data/denoised/noisy/{split}/{nt}/snr{snr}/{utt}.wav"
                    _wav(tmp_path / noisy)
                    _wav(tmp_path / den)
                    mix_rows.append({"split": split, "utt_id": utt, "speaker": spk, "noise_type": nt, "snr_db": snr,
                                         "path": noisy, "clean_path": clean, "transcript": text})
                    # pandas writes this column as 20.0 / 10.0 / 0.0 because clean rows are blank
                    den_rows.append({"split": split, "utt_id": utt, "audio_type": "noisy", "noise_type": nt,
                                         "snr_db": float(snr), "input": noisy, "output": den})
    pd.DataFrame(mix_rows).to_csv(tmp_path / "mixtures.csv", index=False)
    pd.DataFrame(den_rows).to_csv(tmp_path / "denoised_metadata.csv", index=False)
    return tmp_path


def _manifest(project: Path, split: str = "dev", **kw) -> pd.DataFrame:
    return ev.build_manifest(project / "mixtures.csv", project / "denoised_metadata.csv", split, **kw)


def _run(m, transcriber, normalizer, out, project, conditions=ev.CONDITIONS, selection="full", **kw):
    frozen = ev.frozen_config(transcriber.info, normalizer.identifier, "dev", selection, conditions)
    return ev.run_inference(m, transcriber, normalizer, out, frozen, project, **kw)


@pytest.fixture(scope="module")
def normalizer() -> ev.TextNormalizer:
    return ev.TextNormalizer()


class FakeTranscriber:
    """Returns a fixed hypothesis; can fail after `fail_after` calls to simulate a crash."""

    def __init__(self, text: str = "hello world", fail_after: int | None = None, **info):
        self.text, self.fail_after, self.calls = text, fail_after, 0
        self.info = {"model_key": "fake", "model_id": "fake/model", "revision_requested": "main",
                     "resolved_commit": "abc123", "decoding": {"method": "fixed"},
                     "device": "cpu", "dtype": "torch.float32", "device_name": "Fake CPU", **info}

    def transcribe(self, audio):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated crash")
        return self.text

    def synchronize(self):
        pass


# --------------------------------------------------------------------------- normalisation
def test_normalizer_matches_librispeech_and_whisper_styles(normalizer):
    assert normalizer("HE SAID TWENTY FIVE PERCENT") == normalizer("He said 25%.")
    assert normalizer("I'M GOING HOME") == normalizer("I'm going home!")
    assert normalizer("MISTER SMITH") == normalizer("Mr. Smith")
    assert normalizer("  HELLO,   WORLD  ") == "hello world"


def test_normalizer_handles_empty_and_missing(normalizer):
    assert normalizer("") == ""
    assert normalizer(None) == ""
    assert normalizer(float("nan")) == ""


def test_normalizer_identifier_records_spelling_mapping(tmp_path):
    assert ev.TextNormalizer().identifier.endswith("spelling-none")
    mapping = tmp_path / "normalizer.json"
    mapping.write_text('{"colour": "color"}')
    n = ev.TextNormalizer(mapping)
    assert n("COLOUR") == "color"
    assert not n.identifier.endswith("spelling-none")


# --------------------------------------------------------------------------- metrics
def test_known_wer_counts():
    e = ev.utterance_errors("the cat sat on the mat", "the cat sit on mat")
    assert (e["ref_words"], e["substitutions"], e["deletions"], e["insertions"]) == (6, 1, 1, 0)
    e = ev.utterance_errors("a b", "a b c d")
    assert (e["ref_words"], e["insertions"]) == (2, 2)  # WER 100% from insertions alone


def test_known_cer_counts():
    e = ev.utterance_errors("abc", "abd")
    assert (e["ref_chars"], e["char_substitutions"], e["char_deletions"], e["char_insertions"]) == (3, 1, 0, 0)
    e = ev.utterance_errors("ab cd", "ab")  # spaces count as characters
    assert (e["ref_chars"], e["char_deletions"]) == (5, 3)


def test_empty_hypothesis_is_all_deletions_and_empty_reference_rejected():
    e = ev.utterance_errors("one two three", "")
    assert e["deletions"] == 3 and e["ref_words"] == 3
    with pytest.raises(ValueError):
        ev.utterance_errors("", "something")


def _pred_rows(model="m", cond="noisy", nt="speech", snr=20, n=2, start=0, errs=None):
    errs = errs or {}
    base = {"model": model, "split": "dev", "condition": cond, "noise_type": nt, "snr_db": snr, "device": "cpu",
            "dtype": "torch.float32", "device_name": "GPU-A", "normalizer_id": "norm",
            "audio_seconds": 10.0, "inference_seconds": 1.0}
    base.update(dict.fromkeys(ev.ERROR_COLUMNS, 0))
    rows = []
    for i in range(n):
        r = dict(base, record_id=f"dev/{cond}/{nt}/snr{snr}/u{start + i}")
        r.update(errs.get(i, {}))
        rows.append(r)
    return rows


def _pred_df(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in ev.PREDICTION_COLUMNS:
        if c not in df:
            df[c] = ""
    df["snr_db"] = ev.coerce_snr(df["snr_db"])
    return df


def test_corpus_level_aggregation_is_not_a_mean_of_utterance_rates():
    rows = _pred_rows(n=2, errs={
        0: {"ref_words": 2, "hits": 1, "substitutions": 1, "ref_chars": 10, "char_hits": 9, "char_substitutions": 1,
                "audio_seconds": 2.0, "inference_seconds": 1.0},
        1: {"ref_words": 8, "hits": 8, "ref_chars": 30, "char_hits": 30,
            "audio_seconds": 8.0, "inference_seconds": 1.0},
    })
    out = ev.aggregate(_pred_df(rows), ev.GROUP_COLUMNS)
    assert len(out) == 1
    row = out.iloc[0]
    assert row.wer == pytest.approx(1 / 10)  # mean of per-utterance WER would be 0.25
    assert row.cer == pytest.approx(1 / 40)
    assert row.rtf == pytest.approx(2.0 / 10.0)  # total inference / total audio
    assert row.n_records == 2


def test_summary_levels_cover_model_split_condition_noise_snr():
    rows = (_pred_rows(cond="clean", nt="none", snr=None, n=1)
            + _pred_rows(nt="speech", snr=20, errs={0: {"ref_words": 4, "deletions": 2}})
            + _pred_rows(nt="music", snr=0, errs={0: {"ref_words": 4, "insertions": 4}}))
    s = ev.summarize(_pred_df(rows))
    cell = s[s.level == "cell"]
    assert set(zip(cell.condition, cell.noise_type, cell.snr_db, strict=True)) == {
        ("clean", "none", "none"), ("noisy", "speech", "20"), ("noisy", "music", "0")}
    overall = s[(s.level == "condition") & (s.condition == "noisy")].iloc[0]
    assert overall.wer == pytest.approx(6 / 8) and overall.n_records == 4
    assert {"condition_noise_type", "condition_snr"} <= set(s.level)


# --------------------------------------------------------------------------- manifest
def test_manifest_has_clean_noisy_and_denoised_rows(project):
    m = _manifest(project, expected_utterances=2)
    counts = m.condition.value_counts().to_dict()
    assert counts == {"clean": 2, "noisy": 18, "denoised_noisy": 18}
    assert m.record_id.is_unique
    assert not m.record_id.str.contains(r"snr\d+\.0").any()
    assert not m.audio_path.str.contains(r"snr\d+\.0").any()

    clean = m[m.condition == "clean"]
    assert clean.audio_path.str.startswith("data/raw/LibriSpeech/").all()  # original recordings
    assert clean.snr_db.isna().all() and (clean.noise_type == "none").all()

    den = m[(m.condition == "denoised_noisy") & (m.utt_id == "2-20-0002") & (m.noise_type == "music")
            & (m.snr_db == 10)]
    assert den.audio_path.tolist() == ["data/denoised/noisy/dev/music/snr10/2-20-0002.wav"]
    assert den.record_id.tolist() == ["dev/denoised_noisy/music/snr10/2-20-0002"]
    assert set(m.reference[m.utt_id == "2-20-0002"]) == {"I'M TWENTY FIVE"}


def test_manifest_split_and_condition_filter(project):
    m = _manifest(project, split="test", conditions=["clean", "denoised_noisy"])
    assert m.condition.value_counts().to_dict() == {"clean": 1, "denoised_noisy": 9}
    assert (m.split == "test").all()


def test_expected_count_mismatch_fails(project):
    with pytest.raises(ev.ValidationError, match="expected 100"):
        _manifest(project, expected_utterances=100)


def test_expected_count_formula_matches_project_totals():
    assert sum(ev.expected_counts(ev.EXPECTED_UTTERANCES["dev"]).values()) == 1900
    assert sum(ev.expected_counts(ev.EXPECTED_UTTERANCES["test"]).values()) == 5700


def test_missing_denoised_row_fails(project):
    den = pd.read_csv(project / "denoised_metadata.csv")
    den = den.drop(den.index[(den.audio_type == "noisy")][0])
    den.to_csv(project / "denoised_metadata.csv", index=False)
    with pytest.raises(ev.ValidationError, match="one-to-one"):
        _manifest(project)


def test_duplicate_mixture_rows_fail(project):
    mix = pd.read_csv(project / "mixtures.csv")
    pd.concat([mix, mix.iloc[[0]]]).to_csv(project / "mixtures.csv", index=False)
    with pytest.raises(ev.ValidationError, match="duplicated"):
        _manifest(project)


def test_duplicate_denoised_rows_fail(project):
    den = pd.read_csv(project / "denoised_metadata.csv")
    noisy = den[den.audio_type == "noisy"]
    pd.concat([den, noisy.iloc[[0]]]).to_csv(project / "denoised_metadata.csv", index=False)
    with pytest.raises(ev.ValidationError, match="duplicated denoised"):
        _manifest(project)


def test_missing_required_column_fails(project):
    pd.read_csv(project / "mixtures.csv").drop(columns="transcript").to_csv(project / "mixtures.csv", index=False)
    with pytest.raises(ev.ValidationError, match="missing required columns"):
        _manifest(project)


def test_denoised_path_that_contradicts_keys_fails(project):
    den = pd.read_csv(project / "denoised_metadata.csv")
    i = den.index[(den.audio_type == "noisy") & (den.noise_type == "speech") & (den.snr_db == 20)][0]
    den.loc[i, "output"] = den.loc[i, "output"].replace("snr20", "snr10")
    den.to_csv(project / "denoised_metadata.csv", index=False)
    with pytest.raises(ev.ValidationError, match="do not match"):
        _manifest(project)


def test_duplicate_record_ids_detected():
    m = pd.DataFrame([{"record_id": "dev/clean/u1", "split": "dev", "utt_id": "u1", "speaker": "1",
                       "condition": "clean", "noise_type": "none", "snr_db": pd.NA,
                       "audio_path": "a.wav", "reference": "X"}] * 2)
    with pytest.raises(ev.ValidationError, match="Duplicated record IDs"):
        ev.validate_manifest(m)


def test_coerce_snr():
    s = ev.coerce_snr(pd.Series(["20.0", "10", 0.0, None, ""], dtype=object))
    assert s.tolist()[:3] == [20, 10, 0] and s.isna().tolist() == [False, False, False, True, True]
    with pytest.raises(ev.ValidationError):
        ev.coerce_snr(pd.Series(["20.5"]))
    with pytest.raises(ev.ValidationError):
        ev.coerce_snr(pd.Series(["loud"]))


# --------------------------------------------------------------------------- audio validation
def test_audio_validation_passes_on_good_files(project):
    report = ev.validate_audio_files(_manifest(project), project)
    assert report["files_checked"] == 38


@pytest.mark.parametrize("problem, kwargs, match", [
    ("missing", None, "missing file"),
    ("rate", {"sr": 8000}, "sample rate"),
    ("stereo", {"channels": 2}, "channels"),
    ("nan", {"subtype": "FLOAT", "value": np.nan}, "non-finite"),
])
def test_audio_validation_failures(project, problem, kwargs, match):
    m = _manifest(project)
    target = project / m.loc[m.condition == "noisy", "audio_path"].iloc[0]
    target.unlink()
    if kwargs is not None:
        _wav(target, **kwargs)
    with pytest.raises(ev.ValidationError, match=match):
        ev.validate_audio_files(m, project)


def test_load_audio_rejects_non_finite(tmp_path):
    _wav(tmp_path / "bad.wav", subtype="FLOAT", value=np.inf)
    with pytest.raises(ev.ValidationError, match="non-finite"):
        ev.load_audio(tmp_path / "bad.wav")


# --------------------------------------------------------------------------- pilot selection
def test_pilot_is_balanced_and_paired(project):
    m = ev.select_pilot(_manifest(project), per_cell=1)
    cells = m.groupby(["condition", "noise_type", "snr_db"], dropna=False).size()
    assert len(cells) == 1 + 9 + 9 and (cells == 1).all()
    assert m.utt_id.nunique() == 1
    with pytest.raises(ev.ValidationError):
        ev.select_pilot(_manifest(project), per_cell=3)


# --------------------------------------------------------------------------- resumable inference
def test_inference_is_resumable_without_duplicates(project, normalizer, tmp_path):
    m = _manifest(project)
    out = tmp_path / "out" / "pred.csv"
    crashing = FakeTranscriber(fail_after=5 + 2)  # 2 warm-up calls, then 5 saved records
    with pytest.raises(RuntimeError):
        _run(m, crashing, normalizer, out, project, warmup=2)
    assert len(pd.read_csv(out)) == 5  # each completed record was saved immediately

    resumed = FakeTranscriber()
    result = _run(m, resumed, normalizer, out, project, warmup=0)
    assert result["ran"] == len(m) - 5 and resumed.calls == len(m) - 5
    pred = ev.load_predictions([out])
    assert len(pred) == len(m) and pred.record_id.is_unique
    assert set(pred.record_id) == set(m.record_id)

    again = FakeTranscriber()
    assert _run(m, again, normalizer, out, project)["ran"] == 0
    assert again.calls == 0


def test_prediction_rows_keep_raw_and_normalized_text(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m, FakeTranscriber("I'm 25."), normalizer, out, project, warmup=0)
    pred = ev.load_predictions([out])
    row = pred[pred.utt_id == "2-20-0002"].iloc[0]
    assert row.reference_raw == "I'M TWENTY FIVE" and row.hypothesis_raw == "I'm 25."
    assert row.reference_norm == row.hypothesis_norm == "i am 25"
    assert row.ref_words == 3 and row.substitutions + row.deletions + row.insertions == 0
    assert pd.isna(row.snr_db)
    assert row.inference_seconds >= 0 and row.audio_seconds == pytest.approx(0.1)


def test_partial_last_line_is_dropped_on_resume(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m.iloc[:1], FakeTranscriber(), normalizer, out, project, warmup=0)
    with out.open("a") as f:
        f.write("dev/clean/2-20-0002,fake,dev,2-20")  # crash mid-write
    assert ev.load_completed_ids(out) == {m.record_id.iloc[0]}
    _run(m, FakeTranscriber(), normalizer, out, project, warmup=0)
    assert len(ev.load_predictions([out])) == 2


def test_duplicate_result_records_detected(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m, FakeTranscriber(), normalizer, out, project, warmup=0)
    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join([*lines, lines[1]]))
    with pytest.raises(ev.ValidationError, match="duplicated result records"):
        ev.load_completed_ids(out)
    with pytest.raises(ev.ValidationError, match="Duplicated result records"):
        ev.load_predictions([out])


def test_mixed_normalizers_rejected():
    rows = _pred_rows(n=1) + _pred_rows(model="other", n=1)
    df = _pred_df(rows)
    df.loc[1, "normalizer_id"] = "different"
    with pytest.raises(ev.ValidationError, match="normalizer"):
        ev.summarize(df)


def test_run_info_refuses_changed_configuration(tmp_path):
    out = tmp_path / "pred.csv"
    cfg = dict.fromkeys(ev.FROZEN_RUN_FIELDS, "a")
    ev.write_run_info(out, cfg, {"s": 1})
    ev.write_run_info(out, cfg, {"s": 2})  # same config: resume allowed
    with pytest.raises(ev.ValidationError, match="different configuration"):
        ev.write_run_info(out, {**cfg, "normalizer_id": "b"}, {"s": 3})


# --------------------------------------------------------------------------- CLI and imports
def test_test_split_requires_confirmation():
    with pytest.raises(SystemExit, match="confirm-test-run"):
        ev.main(["run", "--model", "whisper-small", "--split", "test"])


def test_importing_module_does_not_load_torch_or_models():
    code = ("import sys; import asr_evaluation.evaluate_asr; "
            "assert 'torch' not in sys.modules, 'torch imported'; "
            "assert not any(m.startswith('transformers.models.whisper.modeling') for m in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT)


# --------------------------------------------------------------------------- frozen execution settings
@pytest.mark.parametrize("change", [
    {"device": "cuda:0"},
    {"dtype": "torch.float16"},
    {"device_name": "Another GPU"},
    {"conditions": ["clean"]},
], ids=["device", "dtype", "device_name", "conditions"])
def test_resume_refused_when_execution_settings_change(project, normalizer, tmp_path, change):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m.iloc[:1], FakeTranscriber(), normalizer, out, project, conditions=["clean", "noisy"], warmup=0)
    change = dict(change)
    conditions = change.pop("conditions", ["clean", "noisy"])
    with pytest.raises(ev.ValidationError, match="different configuration"):
        _run(m, FakeTranscriber(**change), normalizer, out, project, conditions=conditions, warmup=0)
    assert len(pd.read_csv(out)) == 1  # nothing was appended


def test_resume_allowed_with_identical_settings_and_condition_order(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m.iloc[:1], FakeTranscriber(), normalizer, out, project, conditions=["noisy", "clean"], warmup=0)
    _run(m, FakeTranscriber(), normalizer, out, project, conditions=["clean", "noisy"], warmup=0)
    assert len(pd.read_csv(out)) == 2


def test_prediction_rows_record_execution_details(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m, FakeTranscriber(device="cuda:0", device_name="NVIDIA A10G"), normalizer, out, project, warmup=0)
    pred = ev.load_predictions([out])
    assert set(pred.device) == {"cuda:0"} and set(pred.dtype) == {"torch.float32"}
    assert set(pred.device_name) == {"NVIDIA A10G"}


def test_frozen_config_must_match_loaded_model(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    frozen = ev.frozen_config(FakeTranscriber().info, normalizer.identifier, "dev", "full", ["clean"])
    with pytest.raises(ev.ValidationError, match="does not match the loaded model"):
        ev.run_inference(m, FakeTranscriber(device="cuda:0"), normalizer, tmp_path / "p.csv", frozen, project)


def test_existing_predictions_without_run_info_are_rejected(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    _run(m.iloc[:1], FakeTranscriber(), normalizer, out, project, warmup=0)
    ev.run_info_path(out).unlink()
    with pytest.raises(ev.ValidationError, match=r"run_info\.json is missing"):
        _run(m, FakeTranscriber(), normalizer, out, project, warmup=0)
    assert not ev.run_info_path(out).exists()  # no metadata invented for unknown results
    assert len(pd.read_csv(out)) == 1


def test_run_info_without_predictions_can_resume(project, normalizer, tmp_path):
    m = _manifest(project, conditions=["clean"])
    out = tmp_path / "pred.csv"
    tr = FakeTranscriber()
    ev.write_run_info(out, ev.frozen_config(tr.info, normalizer.identifier, "dev", "full", ev.CONDITIONS), {})
    assert not out.exists()  # e.g. the run failed before its first prediction
    _run(m, tr, normalizer, out, project, warmup=0)
    assert len(pd.read_csv(out)) == 2


# --------------------------------------------------------------------------- device validation
@pytest.mark.parametrize("device, available, count, expected", [
    ("cpu", False, 0, "cpu"),
    ("auto", False, 0, "cpu"),
    ("auto", True, 1, "cuda:0"),
    ("cuda", True, 1, "cuda:0"),
    ("cuda:1", True, 2, "cuda:1"),
])
def test_valid_device_arguments(device, available, count, expected):
    assert ev.resolve_device(device, cuda_available=available, device_count=count) == expected


@pytest.mark.parametrize("device, available, count, match", [
    ("cuda", False, 0, "CUDA is not available"),
    ("cuda:0", False, 0, "CUDA is not available"),
    ("cuda:1", True, 1, "not a valid GPU index"),
    ("cuda:-1", True, 1, "Invalid --device"),
    ("gpu", True, 1, "Invalid --device"),
    ("cuda:x", True, 1, "Invalid --device"),
    ("mps", True, 1, "Invalid --device"),
])
def test_invalid_device_arguments_fail_clearly(device, available, count, match):
    with pytest.raises(ev.ValidationError, match=match):
        ev.resolve_device(device, cuda_available=available, device_count=count)


def test_cli_rejects_invalid_gpu_before_loading_data_or_models(tmp_path, monkeypatch):
    # Pretend one GPU exists so the test is hermetic (no torch import, same result on any machine).
    # The data files do not exist here, so failing on the device proves the check runs first.
    real = ev.resolve_device
    monkeypatch.setattr(ev, "resolve_device", lambda d: real(d, cuda_available=True, device_count=1))
    with pytest.raises(SystemExit, match="cuda:99 is not a valid GPU index"):
        ev.main(["run", "--model", "whisper-small", "--split", "dev", "--device", "cuda:99",
                 "--mixtures", str(tmp_path / "missing.csv")])


# --------------------------------------------------------------------------- mixed execution settings
@pytest.mark.parametrize("col, other", [("device", "cuda:0"), ("dtype", "torch.float16"),
                                        ("device_name", "GPU-B")])
def test_mixed_execution_settings_for_one_model_rejected(col, other):
    df = _pred_df(_pred_rows(n=2))
    df.loc[1, col] = other
    with pytest.raises(ev.ValidationError, match=f"mix different {col}"):
        ev.summarize(df)


def test_cross_model_hardware_difference_warns(capsys):
    df = _pred_df(_pred_rows(model="a", n=1) + _pred_rows(model="b", n=1))
    df.loc[1, "device_name"] = "GPU-B"
    ev.summarize(df)
    assert "cross-model RTF comparison is NOT valid" in capsys.readouterr().err


# --------------------------------------------------------------------------- denoised-clean control
def _add_denoised_clean_wavs(project: Path) -> None:
    den = pd.read_csv(project / "denoised_metadata.csv")
    for out in den.loc[den.audio_type == "clean", "output"]:
        _wav(project / out)


def test_denoised_clean_manifest_is_one_record_per_utterance(project):
    _add_denoised_clean_wavs(project)
    m = _manifest(project, conditions=["denoised_clean"], expected_utterances=2)
    assert m.condition.value_counts().to_dict() == {"denoised_clean": 2}
    assert m.record_id.tolist() == ["dev/denoised_clean/1-10-0001", "dev/denoised_clean/2-20-0002"]
    assert m.audio_path.tolist() == ["data/denoised/clean/dev/1-10-0001.wav", "data/denoised/clean/dev/2-20-0002.wav"]
    assert m.snr_db.isna().all() and (m.noise_type == ev.CLEAN_NOISE_TYPE).all()
    assert set(m.reference[m.utt_id == "2-20-0002"]) == {"I'M TWENTY FIVE"}
    assert ev.validate_audio_files(m, project)["files_checked"] == 2


def test_main_conditions_unchanged_by_control(project):
    assert ev.CONDITIONS == ("clean", "noisy", "denoised_noisy")  # the final analysis depends on this
    assert _manifest(project).condition.value_counts().to_dict() == {"clean": 2, "noisy": 18, "denoised_noisy": 18}


def test_missing_denoised_clean_row_fails(project):
    den = pd.read_csv(project / "denoised_metadata.csv")
    den = den.drop(den.index[(den.audio_type == "clean") & (den.split == "dev")][0])
    den.to_csv(project / "denoised_metadata.csv", index=False)
    with pytest.raises(ev.ValidationError, match="denoised clean metadata do not match"):
        _manifest(project, conditions=["denoised_clean"])


def test_denoised_clean_path_pointing_at_original_fails(project):
    den = pd.read_csv(project / "denoised_metadata.csv")
    clean_rows = den.audio_type == "clean"
    den.loc[clean_rows, "output"] = den.loc[clean_rows, "input"]
    den.to_csv(project / "denoised_metadata.csv", index=False)
    with pytest.raises(ev.ValidationError, match="Denoised clean paths"):
        _manifest(project, conditions=["denoised_clean"])


def test_control_run_gets_its_own_output_file():
    assert ev.default_output("whisper-small", "test", None) == Path("results/asr/test/predictions_whisper-small.csv")
    assert ev.default_output("whisper-small", "test", None, ["denoised_clean"]) == \
        Path("results/asr/test/predictions_whisper-small_denoised_clean.csv")
    assert ev.default_output("whisper-small", "dev", 10, ["denoised_clean"]) == \
        Path("results/asr/pilot/dev/predictions_whisper-small_denoised_clean_pilot10.csv")


def test_control_run_completeness_and_summary(project, normalizer, tmp_path):
    _add_denoised_clean_wavs(project)
    m = _manifest(project, conditions=["denoised_clean"])
    out = tmp_path / "pred_denoised_clean.csv"
    _run(m, FakeTranscriber(), normalizer, out, project, conditions=["denoised_clean"], warmup=0)
    info = json.loads(ev.run_info_path(out).read_text())
    assert info["config"]["conditions"] == ["denoised_clean"]

    pred = ev.load_predictions([out])
    comp = ev.completeness(pred.assign(split="dev")).set_index("condition")
    assert list(comp.index) == ["denoised_clean"]  # main conditions are not expected in a control file
    summary = ev.summarize(pred)
    assert set(summary.level) == {"cell"}  # no noise-type / SNR roll-ups for an unmixed condition
    assert summary.condition.tolist() == ["denoised_clean"]


def test_control_run_refuses_main_predictions_file(project, normalizer, tmp_path):
    _add_denoised_clean_wavs(project)
    out = tmp_path / "pred.csv"
    _run(_manifest(project), FakeTranscriber(), normalizer, out, project, warmup=0)
    with pytest.raises(ev.ValidationError, match="different configuration"):
        _run(_manifest(project, conditions=["denoised_clean"]), FakeTranscriber(), normalizer, out, project,
             conditions=["denoised_clean"], warmup=0)
