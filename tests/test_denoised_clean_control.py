"""Offline tests for asr_evaluation.denoised_clean_control (synthetic predictions, no audio or models)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from asr_evaluation import analyze_results as an
from asr_evaluation import denoised_clean_control as dc
from asr_evaluation import evaluate_asr as ev

N = 20


def _rows(model, split, condition, word_errors):
    rows = []
    for i, e in enumerate(word_errors):
        utt = f"{split}-{i:03d}"
        rows.append({
            "record_id": ev.make_record_id(split, condition, utt), "model": model, "split": split, "utt_id": utt,
            "speaker": str(i % 4), "condition": condition, "noise_type": "none", "snr_db": "",
            "audio_path": f"{utt}.wav", "reference_raw": f"REF {utt}", "hypothesis_raw": f"hyp {e}",
            "reference_norm": f"ref {utt}", "hypothesis_norm": "hyp", "ref_words": 10, "hits": 10 - e,
            "substitutions": e, "deletions": 0, "insertions": 0, "ref_chars": 50, "char_hits": 50 - 2 * e,
            "char_substitutions": 2 * e, "char_deletions": 0, "char_insertions": 0, "audio_seconds": 5.0,
            "inference_seconds": 0.1, "device": "cuda:0", "dtype": "torch.float32", "device_name": "Test GPU",
            "normalizer_id": "norm-v1", "completed_at": "2026-01-01T00:00:00+00:00",
        })
    return rows


def _write(path, rows, conditions, **config_changes):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows)[ev.PREDICTION_COLUMNS].to_csv(path, index=False)
    model, split = rows[0]["model"], rows[0]["split"]
    config = {"model_key": model, "model_id": f"org/{model}", "revision_requested": "abc", "resolved_commit": "abc",
              "decoding": {"x": 1}, "device": "cuda:0", "dtype": "torch.float32", "device_name": "Test GPU",
              "normalizer_id": "norm-v1", "split": split, "selection": "full", "conditions": conditions,
              "sample_rate": 16000, **config_changes}
    ev.run_info_path(path).write_text(json.dumps({"config": config, "sessions": [{}]}))


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setitem(ev.EXPECTED_UTTERANCES, "test", N)
    for model in an.MODELS:
        clean = [1] * N
        # Whisper: denoising adds 1 error to every other utterance; Wav2Vec2: no change at all.
        den = [1 + (i % 2) for i in range(N)] if model == an.WHISPER else clean
        main = _rows(model, "test", "clean", clean) + [
            {**r, "record_id": r["record_id"].replace("/clean/", "/noisy/speech/snr0/"), "condition": "noisy",
             "noise_type": "speech", "snr_db": 0} for r in _rows(model, "test", "clean", [5] * N)]
        _write(an.prediction_path(tmp_path, "test", model), main, list(ev.CONDITIONS))
        _write(dc.control_path(tmp_path, "test", model), _rows(model, "test", "denoised_clean", den),
               ["denoised_clean"])
    return tmp_path


def test_change_and_interval(results):
    out = pd.DataFrame(dc.compare(dc.load_pair(results, "test", an.WHISPER), "test", an.WHISPER, 500, 6312))
    wer = out[(out.metric == "wer")].set_index(["estimand", "condition"])["estimate"]
    assert wer[("rate", "clean")] == pytest.approx(0.10)
    assert wer[("rate", "denoised_clean")] == pytest.approx(0.15)
    change = out[(out.metric == "wer") & (out.estimand == "change_abs")].iloc[0]
    assert change.estimate == pytest.approx(0.05)
    assert change.ci_low <= 0.05 <= change.ci_high and change.ci_excludes_zero
    assert wer[("utterances_worse", "denoised_clean vs clean")] == N // 2
    assert wer[("utterances_unchanged", "denoised_clean vs clean")] == N // 2


def test_no_change_gives_zero_interval(results):
    out = pd.DataFrame(dc.compare(dc.load_pair(results, "test", an.WAV2VEC2), "test", an.WAV2VEC2, 500, 6312))
    change = out[(out.metric == "cer") & (out.estimand == "change_abs")].iloc[0]
    assert change.estimate == 0 and change.ci_low == 0 and change.ci_high == 0 and not change.ci_excludes_zero


def test_only_clean_rows_of_main_run_are_used(results):
    pred = dc.load_pair(results, "test", an.WHISPER)
    assert set(pred.condition) == {"clean", "denoised_clean"} and len(pred) == 2 * N


@pytest.mark.parametrize("field,value", [("resolved_commit", "other"), ("device_name", "Other GPU"),
                                          ("normalizer_id", "norm-v2"), ("selection", "pilot10")])
def test_control_with_different_settings_is_rejected(results, field, value):
    path = dc.control_path(results, "test", an.WHISPER)
    info = json.loads(ev.run_info_path(path).read_text())
    info["config"][field] = value
    ev.run_info_path(path).write_text(json.dumps(info))
    with pytest.raises(ev.ValidationError):
        dc.load_pair(results, "test", an.WHISPER)


def test_incomplete_control_is_rejected(results):
    path = dc.control_path(results, "test", an.WHISPER)
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ev.ValidationError, match="expected 20 clean and 20 denoised_clean"):
        dc.load_pair(results, "test", an.WHISPER)


def test_cli_writes_reports(results, tmp_path):
    reports = tmp_path / "reports"
    dc.main(["--results-dir", str(results), "--reports-dir", str(reports), "--splits", "test", "--n-boot", "200"])
    csv = pd.read_csv(reports / "denoised_clean_control.csv")
    assert set(csv.model) == set(an.MODELS)
    md = (reports / "denoised_clean_control.md").read_text()
    assert "+5.00 pp" in md and "Test set (main result)" in md
