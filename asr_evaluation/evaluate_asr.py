"""
ASR evaluation for "Evaluating Speech Recognition Models Under Background Noise".

Compares openai/whisper-small and facebook/wav2vec2-base-960h on three conditions:

  clean           original LibriSpeech recording (clean_path in mixtures.csv)
  noisy           MUSAN mixture (path in mixtures.csv)
  denoised_noisy  noisereduce output for that mixture (output in denoised_metadata.csv)

plus one optional control condition, run separately (--conditions denoised_clean):

  denoised_clean  noisereduce output for the clean recording (audio_type == clean in
                  denoised_metadata.csv); measures whether denoising alone distorts speech

Metrics are corpus-level WER and CER (with substitution / deletion / insertion
counts) and RTF = total inference seconds / total audio seconds, reported by
model, split, condition, noise type and SNR.

Run from the project root (manifest paths are relative to it):

  python -m asr_evaluation.evaluate_asr manifest  --split dev
  python -m asr_evaluation.evaluate_asr run       --model whisper-small --split dev --pilot-per-cell 5
  python -m asr_evaluation.evaluate_asr summarize --predictions results/asr/dev/predictions_*.csv \\
                                                  --output results/asr/dev/summary.csv

torch and transformers models are imported only inside the model classes, so the
manifest, metric and summary code (and the unit tests) never load a model.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf

# --------------------------------------------------------------------------- constants
SAMPLE_RATE = 16_000
SPLITS = ("dev", "test")
CONDITIONS = ("clean", "noisy", "denoised_noisy")  # main experiment; the final analysis expects exactly these
CONTROL_CONDITIONS = ("denoised_clean",)  # proposal's control: does denoising by itself distort speech?
ALL_CONDITIONS = (*CONDITIONS, *CONTROL_CONDITIONS)
UNMIXED_CONDITIONS = ("clean", "denoised_clean")  # one record per utterance, no noise type or SNR
NOISE_TYPES = ("speech", "music", "noise")
SNRS_DB = (20, 10, 0)
CELLS_PER_UTTERANCE = len(NOISE_TYPES) * len(SNRS_DB)  # 9 noisy (and 9 denoised) files per utterance
EXPECTED_UTTERANCES = {"dev": 100, "test": 300}
CLEAN_NOISE_TYPE = "none"
WHISPER_MAX_SECONDS = 30.0
PILOT_SEED = 6312

DEFAULT_MIXTURES = Path("data/prepared/mixtures.csv")
DEFAULT_DENOISED_METADATA = Path("data/denoised/denoised_metadata.csv")

JOIN_KEYS = ["split", "utt_id", "noise_type", "snr_db"]
MIXTURE_COLUMNS = ["split", "utt_id", "speaker", "noise_type", "snr_db", "path", "clean_path", "transcript"]
DENOISED_COLUMNS = ["split", "utt_id", "audio_type", "noise_type", "snr_db", "output"]
MANIFEST_COLUMNS = [
    "record_id", "split", "utt_id", "speaker", "condition", "noise_type", "snr_db", "audio_path", "reference",
]
ERROR_COLUMNS = [
    "ref_words", "hits", "substitutions", "deletions", "insertions",
    "ref_chars", "char_hits", "char_substitutions", "char_deletions", "char_insertions",
]
PREDICTION_COLUMNS = [
    "record_id", "model", "split", "utt_id", "speaker", "condition", "noise_type", "snr_db", "audio_path",
    "reference_raw", "hypothesis_raw", "reference_norm", "hypothesis_norm",
    *ERROR_COLUMNS,
    "audio_seconds", "inference_seconds", "device", "dtype", "device_name", "normalizer_id", "completed_at",
]
# Execution settings that must be identical within one model's results (RTF is invalid otherwise).
EXECUTION_COLUMNS = ("device", "dtype", "device_name")
GROUP_COLUMNS = ["model", "split", "condition", "noise_type", "snr_db"]

MODELS = {
    "whisper-small": {
        "model_id": "openai/whisper-small",
        "family": "whisper",
        "decoding": {
            "language": "en", "task": "transcribe", "num_beams": 1, "do_sample": False,
            "return_timestamps": False, "temperature_fallback": False,
        },
    },
    "wav2vec2-base-960h": {
        "model_id": "facebook/wav2vec2-base-960h",
        "family": "wav2vec2",
        "decoding": {"method": "ctc_argmax", "language_model": None},
    },
}


class ValidationError(ValueError):
    """Raised when a manifest, audio file or result file fails a check."""


# --------------------------------------------------------------------------- helpers
def _fail(message: str, examples: Iterable | None = None, limit: int = 10) -> None:
    if examples is not None:
        examples = list(examples)
        shown = "\n  ".join(str(e) for e in examples[:limit])
        more = f"\n  ... and {len(examples) - limit} more" if len(examples) > limit else ""
        message = f"{message} ({len(examples)} total):\n  {shown}{more}"
    raise ValidationError(message)


def require_columns(df: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        _fail(f"{name} is missing required columns: {missing}")


def coerce_snr(values: pd.Series, name: str = "snr_db") -> pd.Series:
    """Parse SNRs such as 20, '20' or '20.0' into nullable integers (blank stays <NA>).

    Prevents 20.0 from ever being formatted as 'snr20.0'.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    blank = values.isna() | (values.astype("string").str.strip() == "")
    unparsable = numeric.isna() & ~blank
    if unparsable.any():
        _fail(f"{name} has non-numeric values", values[unparsable].unique())
    present = numeric.dropna()
    non_integer = present[(present - present.round()).abs() > 1e-9]
    if len(non_integer):
        _fail(f"{name} has non-integer SNR values", non_integer.unique())
    return numeric.round().astype("Int64")


def make_record_id(split: str, condition: str, utt_id: str, noise_type: str | None = None,
                   snr_db: int | None = None) -> str:
    if condition in UNMIXED_CONDITIONS:
        return f"{split}/{condition}/{utt_id}"
    return f"{split}/{condition}/{noise_type}/snr{int(snr_db)}/{utt_id}"


def expected_counts(n_utterances: int, conditions: Sequence[str] = CONDITIONS) -> dict[str, int]:
    per_condition = {"clean": n_utterances, "noisy": n_utterances * CELLS_PER_UTTERANCE,
                     "denoised_noisy": n_utterances * CELLS_PER_UTTERANCE, "denoised_clean": n_utterances}
    return {c: per_condition[c] for c in conditions}


def resolve_path(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


# --------------------------------------------------------------------------- manifest
def load_mixtures(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"split": str, "utt_id": str, "speaker": str, "noise_type": str})
    require_columns(df, MIXTURE_COLUMNS, str(path))
    df["snr_db"] = coerce_snr(df["snr_db"], f"{path}: snr_db")
    for col, allowed in (("split", SPLITS), ("noise_type", NOISE_TYPES), ("snr_db", SNRS_DB)):
        bad = ~df[col].isin(allowed)
        if bad.any():
            _fail(f"{path}: unexpected {col} values", df.loc[bad, col].astype(str).unique())
    for col in ("path", "clean_path", "transcript"):
        empty = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if empty.any():
            _fail(f"{path}: empty {col}", df.loc[empty, "utt_id"])
    dup = df.duplicated(JOIN_KEYS, keep=False)
    if dup.any():
        _fail(f"{path}: duplicated (split, utt_id, noise_type, snr_db) rows",
              df.loc[dup, JOIN_KEYS].drop_duplicates().itertuples(index=False))
    return df


def load_denoised_noisy(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"split": str, "utt_id": str, "audio_type": str, "noise_type": str})
    require_columns(df, DENOISED_COLUMNS, str(path))
    df = df[df["audio_type"] == "noisy"].copy()
    if df.empty:
        _fail(f"{path}: no rows with audio_type == 'noisy'")
    df["snr_db"] = coerce_snr(df["snr_db"], f"{path}: snr_db")
    if df["snr_db"].isna().any():
        _fail(f"{path}: noisy rows with missing snr_db", df.loc[df["snr_db"].isna(), "utt_id"])
    dup = df.duplicated(JOIN_KEYS, keep=False)
    if dup.any():
        _fail(f"{path}: duplicated denoised rows",
              df.loc[dup, JOIN_KEYS].drop_duplicates().itertuples(index=False))
    return df[[*JOIN_KEYS, "output"]].rename(columns={"output": "denoised_path"})


def load_denoised_clean(path: Path) -> pd.DataFrame:
    """Denoised versions of the clean recordings: one row per (split, utt_id)."""
    df = pd.read_csv(path, dtype={"split": str, "utt_id": str, "audio_type": str})
    require_columns(df, ["split", "utt_id", "audio_type", "output"], str(path))
    df = df[df["audio_type"] == "clean"].copy()
    if df.empty:
        _fail(f"{path}: no rows with audio_type == 'clean'")
    dup = df.duplicated(["split", "utt_id"], keep=False)
    if dup.any():
        _fail(f"{path}: duplicated denoised clean rows",
              df.loc[dup, ["split", "utt_id"]].drop_duplicates().itertuples(index=False))
    return df[["split", "utt_id", "output"]].rename(columns={"output": "denoised_clean_path"})


def build_manifest(mixtures_csv: Path, denoised_csv: Path, split: str,
                   conditions: Sequence[str] = CONDITIONS,
                   expected_utterances: int | None = None) -> pd.DataFrame:
    """One row per (utterance, condition, noise type, SNR) for one split."""
    if split not in SPLITS:
        _fail(f"Unknown split {split!r}; expected one of {SPLITS}")
    unknown = set(conditions) - set(ALL_CONDITIONS)
    if unknown:
        _fail(f"Unknown conditions {sorted(unknown)}; expected a subset of {ALL_CONDITIONS}")

    mix = load_mixtures(mixtures_csv)
    mix = mix[mix["split"] == split].reset_index(drop=True)
    if mix.empty:
        _fail(f"{mixtures_csv}: no rows for split {split!r}")

    # Each utterance must have one clean file, one transcript and the full 3 x 3 noise grid.
    per_utt = mix.groupby("utt_id").agg(
        n_clean=("clean_path", "nunique"), n_text=("transcript", "nunique"),
        n_speaker=("speaker", "nunique"), n_cells=("noise_type", "size"))
    inconsistent = per_utt[(per_utt.n_clean != 1) | (per_utt.n_text != 1) | (per_utt.n_speaker != 1)]
    if len(inconsistent):
        _fail("Utterances with conflicting clean_path / transcript / speaker", inconsistent.index)
    incomplete = per_utt[per_utt.n_cells != CELLS_PER_UTTERANCE]
    if len(incomplete):
        _fail(f"Utterances without exactly {CELLS_PER_UTTERANCE} noisy mixtures", incomplete.index)
    n_utts = len(per_utt)
    if expected_utterances is not None and n_utts != expected_utterances:
        _fail(f"Split {split!r} has {n_utts} utterances, expected {expected_utterances}")

    parts = []
    if "clean" in conditions:
        clean = mix.drop_duplicates("utt_id").copy()
        clean["condition"] = "clean"
        clean["noise_type"] = CLEAN_NOISE_TYPE
        clean["snr_db"] = pd.array([pd.NA] * len(clean), dtype="Int64")
        clean["audio_path"] = clean["clean_path"]
        parts.append(clean)
    if "noisy" in conditions:
        noisy = mix.copy()
        noisy["condition"] = "noisy"
        noisy["audio_path"] = noisy["path"]
        parts.append(noisy)
    if "denoised_noisy" in conditions:
        den = load_denoised_noisy(denoised_csv)
        den = den[den["split"] == split]
        merged = mix.merge(den, on=JOIN_KEYS, how="outer", validate="one_to_one", indicator=True)
        missing = merged[merged["_merge"] != "both"]
        if len(missing):
            _fail(f"Mixtures and denoised metadata do not match one-to-one for split {split!r} "
                  "(left_only = no denoised file, right_only = denoised row without a mixture)",
                  missing[[*JOIN_KEYS, "_merge"]].itertuples(index=False))
        bad_path = [
            (r.utt_id, r.noise_type, r.snr_db, r.denoised_path)
            for r in merged.itertuples(index=False)
            if not {f"snr{int(r.snr_db)}", r.noise_type, r.split}.issubset(Path(str(r.denoised_path)).parts)
            or Path(str(r.denoised_path)).stem != r.utt_id
            or str(r.denoised_path) == str(r.path)
        ]
        if bad_path:
            _fail("Denoised paths that do not match their (split, noise_type, snr_db, utt_id) keys", bad_path)
        merged["condition"] = "denoised_noisy"
        merged["audio_path"] = merged["denoised_path"]
        parts.append(merged)
    if "denoised_clean" in conditions:
        den = load_denoised_clean(denoised_csv)
        den = den[den["split"] == split]
        utts = mix.drop_duplicates("utt_id")
        merged = utts.merge(den, on=["split", "utt_id"], how="outer", validate="one_to_one", indicator=True)
        missing = merged[merged["_merge"] != "both"]
        if len(missing):
            _fail(f"Utterances and denoised clean metadata do not match one-to-one for split {split!r} "
                  "(left_only = no denoised clean file, right_only = denoised row without an utterance)",
                  missing[["split", "utt_id", "_merge"]].itertuples(index=False))
        bad_path = [
            (r.utt_id, r.denoised_clean_path)
            for r in merged.itertuples(index=False)
            if not {"clean", r.split}.issubset(Path(str(r.denoised_clean_path)).parts)
            or Path(str(r.denoised_clean_path)).stem != r.utt_id
            or str(r.denoised_clean_path) == str(r.clean_path)
        ]
        if bad_path:
            _fail("Denoised clean paths that do not match their (split, utt_id) keys", bad_path)
        merged["condition"] = "denoised_clean"
        merged["noise_type"] = CLEAN_NOISE_TYPE
        merged["snr_db"] = pd.array([pd.NA] * len(merged), dtype="Int64")
        merged["audio_path"] = merged["denoised_clean_path"]
        parts.append(merged)

    manifest = pd.concat(parts, ignore_index=True)
    manifest["snr_db"] = manifest["snr_db"].astype("Int64")
    manifest["reference"] = manifest["transcript"]
    manifest["record_id"] = [
        make_record_id(r.split, r.condition, r.utt_id, r.noise_type, r.snr_db)
        for r in manifest.itertuples(index=False)
    ]
    manifest["_c"] = manifest["condition"].map({c: i for i, c in enumerate(ALL_CONDITIONS)})
    manifest["_n"] = manifest["noise_type"].map({n: i for i, n in enumerate((CLEAN_NOISE_TYPE, *NOISE_TYPES))})
    manifest["_s"] = -manifest["snr_db"].fillna(999)
    manifest = (manifest.sort_values(["_c", "_n", "_s", "utt_id"])[MANIFEST_COLUMNS].reset_index(drop=True))
    validate_manifest(manifest, n_utterances=n_utts, conditions=conditions)
    return manifest


def validate_manifest(manifest: pd.DataFrame, n_utterances: int | None = None,
                      conditions: Sequence[str] = CONDITIONS) -> None:
    require_columns(manifest, MANIFEST_COLUMNS, "manifest")
    dup = manifest["record_id"].duplicated(keep=False)
    if dup.any():
        _fail("Duplicated record IDs in manifest", manifest.loc[dup, "record_id"].unique())
    if manifest["record_id"].str.contains(r"snr\d+\.\d", regex=True).any():
        _fail("Record IDs contain non-integer SNR folders (e.g. snr20.0)")
    if n_utterances is not None:
        actual = manifest["condition"].value_counts().to_dict()
        expected = expected_counts(n_utterances, conditions)
        if {c: actual.get(c, 0) for c in ALL_CONDITIONS if c in conditions or c in actual} != expected:
            _fail(f"Manifest counts {actual} do not match expected {expected}")


def validate_audio_files(manifest: pd.DataFrame, root: Path = Path("."), read_samples: bool = True) -> dict:
    """Check every audio file: exists, 16 kHz, mono, non-empty and (optionally) finite samples."""
    errors: list[str] = []
    frames_by_utt: dict[str, set[int]] = {}
    paths = manifest[["utt_id", "audio_path"]].drop_duplicates("audio_path")
    for r in paths.itertuples(index=False):
        p = resolve_path(r.audio_path, root)
        if not p.is_file():
            errors.append(f"missing file: {p}")
            continue
        try:
            info = sf.info(str(p))
        except (RuntimeError, OSError) as exc:  # sf.LibsndfileError subclasses RuntimeError
            errors.append(f"unreadable: {p} ({exc})")
            continue
        if info.samplerate != SAMPLE_RATE:
            errors.append(f"sample rate {info.samplerate} != {SAMPLE_RATE}: {p}")
        if info.channels != 1:
            errors.append(f"{info.channels} channels (expected mono): {p}")
        if info.frames <= 0:
            errors.append(f"empty audio: {p}")
        if read_samples and info.frames > 0:
            x, _ = sf.read(str(p), dtype="float32")
            if not np.all(np.isfinite(x)):
                errors.append(f"non-finite samples: {p}")
        frames_by_utt.setdefault(r.utt_id, set()).add(info.frames)
    if errors:
        _fail("Audio validation failed", errors)
    length_mismatch = sorted(u for u, f in frames_by_utt.items() if len(f) > 1)
    if length_mismatch:
        print(f"[warn] {len(length_mismatch)} utterances have different sample counts across "
              f"conditions (e.g. {length_mismatch[:3]})", file=sys.stderr)
    return {"files_checked": len(paths), "samples_checked": read_samples,
            "utterances_with_length_mismatch": len(length_mismatch)}


def select_pilot(manifest: pd.DataFrame, per_cell: int, seed: int = PILOT_SEED) -> pd.DataFrame:
    """Keep the same `per_cell` utterances in every (condition, noise type, SNR) cell.

    Utterances are drawn so that distinct speakers are used before any speaker repeats.
    """
    utts = manifest[["utt_id", "speaker"]].drop_duplicates("utt_id").sort_values("utt_id")
    if not 1 <= per_cell <= len(utts):
        _fail(f"--pilot-per-cell must be between 1 and {len(utts)}, got {per_cell}")
    rng = np.random.default_rng(seed)
    utts = utts.iloc[rng.permutation(len(utts))].copy()
    utts["order"] = np.arange(len(utts))
    utts["speaker_rank"] = utts.groupby("speaker").cumcount()
    chosen = set(utts.sort_values(["speaker_rank", "order"]).head(per_cell)["utt_id"])
    return manifest[manifest["utt_id"].isin(chosen)].reset_index(drop=True)


# --------------------------------------------------------------------------- audio
def load_audio(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if sr != SAMPLE_RATE:
        _fail(f"{path}: sample rate {sr} != {SAMPLE_RATE}")
    if audio.ndim != 1:
        _fail(f"{path}: expected mono audio, got shape {audio.shape}")
    if audio.size == 0:
        _fail(f"{path}: empty audio")
    if not np.all(np.isfinite(audio)):
        _fail(f"{path}: non-finite samples")
    return audio


# --------------------------------------------------------------------------- text normalisation
class TextNormalizer:
    """Whisper's EnglishTextNormalizer, applied identically to references and both models' outputs.

    `spelling_mapping` is Whisper's British->American map (normalizer.json in the
    openai/whisper-* repos). It is optional; whichever choice is made is recorded in
    `identifier`, and summaries refuse to mix results produced with different normalizers.
    """

    def __init__(self, spelling_mapping: Path | None = None):
        import transformers
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        mapping, tag = {}, "none"
        if spelling_mapping is not None:
            raw = Path(spelling_mapping).read_bytes()
            mapping = json.loads(raw)
            tag = hashlib.sha256(raw).hexdigest()[:12]
        self._normalize = EnglishTextNormalizer(mapping)
        self.identifier = f"whisper-EnglishTextNormalizer/transformers-{transformers.__version__}/spelling-{tag}"

    def __call__(self, text: str | None) -> str:
        if text is None or (isinstance(text, float) and np.isnan(text)):
            text = ""
        return " ".join(self._normalize(str(text)).split())


# --------------------------------------------------------------------------- metrics
def utterance_errors(reference: str, hypothesis: str) -> dict[str, int]:
    """Word and character edit counts for one normalised (reference, hypothesis) pair."""
    if not reference.strip():
        raise ValueError("Reference is empty after normalisation; WER is undefined")
    w = jiwer.process_words(reference, hypothesis)
    c = jiwer.process_characters(reference, hypothesis)
    return {
        "ref_words": w.hits + w.substitutions + w.deletions, "hits": w.hits,
        "substitutions": w.substitutions, "deletions": w.deletions, "insertions": w.insertions,
        "ref_chars": c.hits + c.substitutions + c.deletions, "char_hits": c.hits,
        "char_substitutions": c.substitutions, "char_deletions": c.deletions,
        "char_insertions": c.insertions,
    }


def aggregate(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Corpus-level metrics: errors and seconds are summed before dividing."""
    sums = [*ERROR_COLUMNS, "audio_seconds", "inference_seconds"]
    g = df.groupby(list(by), dropna=False, sort=False)
    out = g[sums].sum().join(g.size().rename("n_records")).reset_index()
    out["wer"] = (out.substitutions + out.deletions + out.insertions) / out.ref_words
    out["cer"] = (out.char_substitutions + out.char_deletions + out.char_insertions) / out.ref_chars
    out["rtf"] = out.inference_seconds / out.audio_seconds
    return out


def check_predictions(pred: pd.DataFrame) -> None:
    require_columns(pred, PREDICTION_COLUMNS, "predictions")
    dup = pred.duplicated(["model", "record_id"], keep=False)
    if dup.any():
        _fail("Duplicated result records", pred.loc[dup, ["model", "record_id"]].drop_duplicates()
              .itertuples(index=False))
    norms = pred.groupby("model")["normalizer_id"].nunique()
    if (norms > 1).any():
        _fail("Results for one model were produced with different text normalizers", norms[norms > 1].index)
    if pred["normalizer_id"].nunique() > 1:
        _fail("Models were scored with different text normalizers", pred["normalizer_id"].unique())
    for col in EXECUTION_COLUMNS:
        mixed = pred.groupby("model")[col].nunique()
        if (mixed > 1).any():
            examples = [f"{m}: {sorted(pred.loc[pred.model == m, col].unique())}" for m in mixed[mixed > 1].index]
            _fail(f"Results for one model mix different {col} values, so its RTF is invalid", examples)
    if pred["model"].nunique() > 1:
        for col in ("device", "device_name"):
            per_model = pred.groupby("model")[col].first()
            if per_model.nunique() > 1:
                print(f"[warn] models were run with different {col} values ({per_model.to_dict()}); "
                      "WER/CER are comparable but cross-model RTF comparison is NOT valid.", file=sys.stderr)


def load_predictions(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"record_id": str, "utt_id": str, "speaker": str,
                                    "noise_type": str, "split": str, "model": str},
                          keep_default_na=False, na_values={"snr_db": [""]}) for p in paths]
    pred = pd.concat(frames, ignore_index=True)
    require_columns(pred, PREDICTION_COLUMNS, "predictions")
    pred["snr_db"] = coerce_snr(pred["snr_db"])
    for col in ERROR_COLUMNS:
        pred[col] = pd.to_numeric(pred[col]).astype(int)
    for col in ("audio_seconds", "inference_seconds"):
        pred[col] = pd.to_numeric(pred[col]).astype(float)
    check_predictions(pred)
    return pred


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    """Rows at four levels: each cell, condition x noise type, condition x SNR, and condition overall."""
    check_predictions(pred)
    df = pred.copy()
    df["snr_db"] = df["snr_db"].astype("string").fillna("none")
    levels = [aggregate(df, GROUP_COLUMNS).assign(level="cell")]
    noisy = df[~df["condition"].isin(UNMIXED_CONDITIONS)]
    if len(noisy):
        levels.append(aggregate(noisy.assign(snr_db="all"), GROUP_COLUMNS).assign(level="condition_noise_type"))
        levels.append(aggregate(noisy.assign(noise_type="all"), GROUP_COLUMNS).assign(level="condition_snr"))
        levels.append(aggregate(noisy.assign(noise_type="all", snr_db="all"), GROUP_COLUMNS)
                      .assign(level="condition"))
    out = pd.concat(levels, ignore_index=True)
    order = {
        "condition": {c: i for i, c in enumerate(ALL_CONDITIONS)},
        "noise_type": {n: i for i, n in enumerate((CLEAN_NOISE_TYPE, *NOISE_TYPES, "all"))},
        "snr_db": {s: i for i, s in enumerate(("none", *(str(s) for s in SNRS_DB), "all"))},
    }
    keys = ["model", "split"] + [f"_{k}" for k in order]
    for k, m in order.items():
        out[f"_{k}"] = out[k].map(m).fillna(99)
    out = out.sort_values(keys).drop(columns=[f"_{k}" for k in order]).reset_index(drop=True)
    cols = ["model", "split", "condition", "noise_type", "snr_db", "level", "n_records",
            "wer", "cer", "rtf", *ERROR_COLUMNS, "audio_seconds", "inference_seconds"]
    return out[cols]


def completeness(pred: pd.DataFrame) -> pd.DataFrame:
    """Records per (model, split, condition) against the full-split expectation.

    The three main conditions are expected whenever any of them is present; a control
    condition is expected only when it is present (it lives in its own predictions file).
    """
    rows = []
    for (model, split), g in pred.groupby(["model", "split"]):
        counts = g["condition"].value_counts()
        present = set(counts.index)
        wanted = [c for c in ALL_CONDITIONS if c in present or (c in CONDITIONS and present & set(CONDITIONS))]
        for cond, exp in expected_counts(EXPECTED_UTTERANCES[split], wanted).items():
            rows.append({"model": model, "split": split, "condition": cond,
                         "records": int(counts.get(cond, 0)), "expected_full_split": exp})
    out = pd.DataFrame(rows)
    out["complete"] = out["records"] == out["expected_full_split"]
    return out


# --------------------------------------------------------------------------- models
class Transcriber(Protocol):
    info: dict

    def transcribe(self, audio: np.ndarray) -> str: ...

    def synchronize(self) -> None: ...


class _HFTranscriber:
    def __init__(self, model_key: str, device: str, revision: str):
        import torch
        import transformers

        self.torch = torch
        self.device = device
        self.cfg = MODELS[model_key]
        torch.manual_seed(0)
        self._load(self.cfg["model_id"], revision)
        self.model.to(device).eval()
        self.info = {
            "model_key": model_key,
            "model_id": self.cfg["model_id"],
            "revision_requested": revision,
            "resolved_commit": getattr(self.model.config, "_commit_hash", None),
            "dtype": str(next(self.model.parameters()).dtype),
            "decoding": self.cfg["decoding"],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": device,
            "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else cpu_name(),
        }

    def synchronize(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)


class WhisperTranscriber(_HFTranscriber):
    def _load(self, model_id: str, revision: str) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=self.torch.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) / SAMPLE_RATE > WHISPER_MAX_SECONDS:
            raise ValueError("Audio longer than 30 s needs long-form decoding, which this evaluation does not use")
        feats = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        d = self.cfg["decoding"]
        with self.torch.inference_mode():
            ids = self.model.generate(
                feats.input_features.to(self.device),
                attention_mask=feats.attention_mask.to(self.device),
                language=d["language"], task=d["task"], num_beams=d["num_beams"],
                do_sample=d["do_sample"], return_timestamps=d["return_timestamps"],
            )
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]


class Wav2Vec2Transcriber(_HFTranscriber):
    def _load(self, model_id: str, revision: str) -> None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.processor = Wav2Vec2Processor.from_pretrained(model_id, revision=revision)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id, revision=revision, dtype=self.torch.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        kwargs = {}
        if "attention_mask" in inputs:
            kwargs["attention_mask"] = inputs.attention_mask.to(self.device)
        with self.torch.inference_mode():
            logits = self.model(inputs.input_values.to(self.device), **kwargs).logits
        ids = self.torch.argmax(logits, dim=-1)  # greedy CTC; batch_decode collapses repeats and blanks
        return self.processor.batch_decode(ids)[0]


def load_transcriber(model_key: str, device: str, revision: str) -> Transcriber:
    family = MODELS[model_key]["family"]
    cls = WhisperTranscriber if family == "whisper" else Wav2Vec2Transcriber
    return cls(model_key, device, revision)


DEVICE_PATTERN = re.compile(r"auto|cpu|cuda(?::(\d+))?")


def resolve_device(device: str, cuda_available: bool | None = None, device_count: int | None = None) -> str:
    """Validate --device and return a canonical device ('cpu' or 'cuda:N').

    Accepts auto, cpu, cuda and cuda:N (N must be an available GPU index); 'cuda' means 'cuda:0'.
    `cuda_available` / `device_count` are injectable for offline tests; by default torch is asked.
    """
    match = DEVICE_PATTERN.fullmatch(device.strip()) if isinstance(device, str) else None
    if match is None:
        _fail(f"Invalid --device {device!r}; expected auto, cpu, cuda or cuda:N")
    device = device.strip()
    if device == "cpu":
        return "cpu"
    if cuda_available is None or device_count is None:
        import torch

        cuda_available = torch.cuda.is_available() if cuda_available is None else cuda_available
        device_count = torch.cuda.device_count() if device_count is None else device_count
    if device == "auto":
        return "cuda:0" if cuda_available and device_count > 0 else "cpu"
    if not cuda_available or device_count < 1:
        _fail(f"--device {device} was requested but CUDA is not available on this machine")
    index = int(match.group(1) or 0)
    if index >= device_count:
        _fail(f"--device {device} is not a valid GPU index; available: "
              f"{', '.join(f'cuda:{i}' for i in range(device_count))}")
    return f"cuda:{index}"


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown-cpu"


# --------------------------------------------------------------------------- resumable inference
def run_info_path(output: Path) -> Path:
    return output.with_suffix(".run_info.json")


def load_completed_ids(output: Path) -> set[str]:
    """Record IDs already in `output`. Drops a trailing partially-written line; rejects duplicates."""
    if not output.exists() or output.stat().st_size == 0:
        return set()
    data = output.read_bytes()
    if not data.endswith(b"\n"):
        keep = data[: data.rfind(b"\n") + 1]
        print(f"[resume] removing a partially written last line from {output}", file=sys.stderr)
        output.write_bytes(keep)
        if not keep:
            return set()
    with output.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != PREDICTION_COLUMNS:
            _fail(f"{output} has an unexpected header; refusing to append to it")
        ids = [row[0] for row in reader]
    dups = pd.Series(ids)[pd.Series(ids).duplicated()].unique()
    if len(dups):
        _fail(f"{output} already contains duplicated result records", dups)
    return set(ids)


def _git_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return {"git_commit": commit.strip(), "git_dirty": bool(dirty.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


MODEL_RUN_FIELDS = ("model_key", "model_id", "revision_requested", "resolved_commit", "decoding",
                    "device", "dtype", "device_name")
FROZEN_RUN_FIELDS = (*MODEL_RUN_FIELDS, "normalizer_id", "split", "selection", "conditions", "sample_rate")


def frozen_config(transcriber_info: dict, normalizer_id: str, split: str, selection: str,
                  conditions: Sequence[str]) -> dict:
    """Settings that must not change while a predictions file is being filled."""
    missing = [k for k in MODEL_RUN_FIELDS if k not in transcriber_info]
    if missing:
        _fail(f"Transcriber info is missing run fields: {missing}")
    unknown = set(conditions) - set(ALL_CONDITIONS)
    if unknown:
        _fail(f"Unknown conditions {sorted(unknown)}")
    return {**{k: transcriber_info[k] for k in MODEL_RUN_FIELDS},
            "normalizer_id": normalizer_id, "split": split, "selection": selection,
            "conditions": [c for c in ALL_CONDITIONS if c in conditions],  # canonical order
            "sample_rate": SAMPLE_RATE}


def write_run_info(output: Path, frozen: dict, session: dict) -> None:
    """Record the run configuration; refuse to resume a file produced with a different configuration.

    A non-empty predictions file without its run_info.json is refused: its configuration is unknown.
    A run_info.json without predictions (a run that failed before its first record) may be resumed.
    """
    path = run_info_path(output)
    if not path.exists() and output.exists() and output.stat().st_size > 0:
        _fail(f"{output} already contains results but {path.name} is missing, so the configuration that "
              "produced them is unknown. Refusing to resume; restore the run_info file or use a new --output.")
    if path.exists():
        info = json.loads(path.read_text())
        changed = {k: (info["config"].get(k), frozen.get(k)) for k in FROZEN_RUN_FIELDS
                   if info["config"].get(k) != frozen.get(k)}
        if changed:
            _fail(f"{output} was produced with a different configuration; use a new --output. "
                  f"Changed fields (old, new): {changed}")
        info["sessions"].append(session)
    else:
        info = {"config": frozen, "sessions": [session]}
    path.write_text(json.dumps(info, indent=2, default=str))


def run_inference(manifest: pd.DataFrame, transcriber: Transcriber, normalizer: TextNormalizer,
                  output: Path, frozen: dict, root: Path = Path("."), warmup: int = 2, log_every: int = 50,
                  session_extra: dict | None = None) -> dict:
    """Transcribe every manifest record not yet in `output`, appending one fsync'd row per record.

    `frozen` (from frozen_config) is checked against the output's run_info.json before anything runs.
    """
    for k in ("device", "dtype", "device_name"):
        if frozen.get(k) != transcriber.info.get(k):
            _fail(f"Frozen {k} {frozen.get(k)!r} does not match the loaded model ({transcriber.info.get(k)!r})")
    if set(manifest["split"]) - {frozen["split"]}:
        _fail(f"Manifest contains splits other than the frozen split {frozen['split']!r}")
    if set(manifest["condition"]) - set(frozen["conditions"]):
        _fail(f"Manifest contains conditions outside the frozen conditions {frozen['conditions']}")
    model_key, device = frozen["model_key"], frozen["device"]
    dtype, device_name = frozen["dtype"], frozen["device_name"]

    output.parent.mkdir(parents=True, exist_ok=True)
    session = {"started_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **(session_extra or {})}
    write_run_info(output, frozen, session)
    completed = load_completed_ids(output)
    pending = manifest[~manifest["record_id"].isin(completed)]
    stale = completed - set(manifest["record_id"])
    if stale:
        print(f"[resume] {len(stale)} records in {output} are not in the current selection (kept, not rerun)")
    print(f"[run] {model_key}: {len(completed)} already done, {len(pending)} to run -> {output}")
    if pending.empty:
        return {"completed_before": len(completed), "ran": 0}

    first = load_audio(resolve_path(pending.iloc[0]["audio_path"], root))
    for _ in range(warmup):  # untimed, not saved: CUDA kernels, caches, lazy init
        transcriber.transcribe(first)

    new_file = not output.exists() or output.stat().st_size == 0
    total_audio = total_infer = 0.0
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        if new_file:
            writer.writeheader()
        for i, r in enumerate(pending.itertuples(index=False), 1):
            if r.record_id in completed:  # duplicated within the selection
                _fail(f"Record {r.record_id} would be written twice")
            audio = load_audio(resolve_path(r.audio_path, root))  # file I/O is outside the timed region
            transcriber.synchronize()
            t0 = time.perf_counter()
            hyp_raw = transcriber.transcribe(audio)
            transcriber.synchronize()
            seconds = time.perf_counter() - t0

            hyp_raw = " ".join(str(hyp_raw).splitlines()).strip()  # one CSV line per record
            ref_norm, hyp_norm = normalizer(r.reference), normalizer(hyp_raw)
            audio_seconds = len(audio) / SAMPLE_RATE
            writer.writerow({
                "record_id": r.record_id, "model": model_key, "split": r.split, "utt_id": r.utt_id,
                "speaker": r.speaker, "condition": r.condition, "noise_type": r.noise_type,
                "snr_db": "" if pd.isna(r.snr_db) else int(r.snr_db), "audio_path": r.audio_path,
                "reference_raw": r.reference, "hypothesis_raw": hyp_raw,
                "reference_norm": ref_norm, "hypothesis_norm": hyp_norm,
                **utterance_errors(ref_norm, hyp_norm),
                "audio_seconds": f"{audio_seconds:.6f}", "inference_seconds": f"{seconds:.6f}",
                "device": device, "dtype": dtype, "device_name": device_name,
                "normalizer_id": normalizer.identifier,
                "completed_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            })
            f.flush()
            os.fsync(f.fileno())
            completed.add(r.record_id)
            total_audio += audio_seconds
            total_infer += seconds
            if i % log_every == 0 or i == len(pending):
                print(f"[run] {i}/{len(pending)}  session RTF {total_infer / total_audio:.4f}")
    return {"completed_before": len(completed) - len(pending), "ran": len(pending),
            "session_rtf": total_infer / total_audio}


# --------------------------------------------------------------------------- CLI
def default_output(model: str, split: str, pilot_per_cell: int | None,
                   conditions: Sequence[str] = CONDITIONS) -> Path:
    # Control conditions get their own file, so the main predictions (and their run_info) stay untouched.
    controls = [c for c in CONTROL_CONDITIONS if c in conditions]
    suffix = "".join(f"_{c}" for c in controls)
    if pilot_per_cell:
        return Path(f"results/asr/pilot/{split}/predictions_{model}{suffix}_pilot{pilot_per_cell}.csv")
    return Path(f"results/asr/{split}/predictions_{model}{suffix}.csv")


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--conditions", nargs="+", choices=ALL_CONDITIONS, default=list(CONDITIONS),
                   help="default: the three main conditions; use 'denoised_clean' alone for the control run")
    p.add_argument("--mixtures", type=Path, default=DEFAULT_MIXTURES)
    p.add_argument("--denoised-metadata", type=Path, default=DEFAULT_DENOISED_METADATA)
    p.add_argument("--root", type=Path, default=Path("."), help="project root that manifest paths are relative to")


def cmd_manifest(args) -> None:
    manifest = build_manifest(args.mixtures, args.denoised_metadata, args.split, args.conditions,
                              EXPECTED_UTTERANCES[args.split])
    report = validate_audio_files(manifest, args.root, read_samples=not args.header_only)
    out = args.output or Path(f"data/asr/manifest_{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    print(manifest.groupby("condition", sort=False).size().to_string())
    print(f"total {len(manifest)} records; audio check {report}; written to {out}")


def cmd_run(args) -> None:
    if args.split == "test" and not args.confirm_test_run:
        raise SystemExit("Refusing to run the test split without --confirm-test-run. "
                         "Run test only after all development decisions are frozen.")
    if args.split == "test" and args.pilot_per_cell:
        raise SystemExit("Pilots are for the dev split only.")
    device = resolve_device(args.device)  # fail early, before reading data or loading a model
    manifest = build_manifest(args.mixtures, args.denoised_metadata, args.split, args.conditions,
                              EXPECTED_UTTERANCES[args.split])
    if args.pilot_per_cell:
        manifest = select_pilot(manifest, args.pilot_per_cell)
    # Header checks for everything up front; finite-sample checks happen as each file is loaded.
    validate_audio_files(manifest, args.root, read_samples=False)
    output = args.output or default_output(args.model, args.split, args.pilot_per_cell, args.conditions)

    if not run_info_path(output).exists() and output.exists() and output.stat().st_size > 0:
        _fail(f"{output} already contains results but {run_info_path(output).name} is missing; "
              "refusing to resume (checked before loading the model).")

    normalizer = TextNormalizer(args.spelling_mapping)
    transcriber = load_transcriber(args.model, device, args.revision)
    selection = f"pilot{args.pilot_per_cell}" if args.pilot_per_cell else "full"
    frozen = frozen_config(transcriber.info, normalizer.identifier, args.split, selection, args.conditions)
    session = {"python": platform.python_version(), "argv": sys.argv, **transcriber.info, **_git_state()}
    print(f"[run] manifest: {manifest.groupby('condition', sort=False).size().to_dict()}")
    print(run_inference(manifest, transcriber, normalizer, output, frozen, args.root,
                        warmup=args.warmup, session_extra=session))


def cmd_summarize(args) -> None:
    pred = load_predictions(args.predictions)
    comp = completeness(pred)
    print(comp.to_string(index=False))
    if args.require_complete and not comp["complete"].all():
        raise SystemExit("Some (model, split, condition) groups are incomplete.")
    summary = summarize(pred)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    view = summary[summary.level.isin(["cell", "condition"])]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(view[["model", "split", "condition", "noise_type", "snr_db", "n_records", "wer", "cer", "rtf"]]
              .round(4).to_string(index=False))
    print(f"summary written to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="build and fully validate the evaluation manifest")
    _add_data_args(m)
    m.add_argument("--output", type=Path, default=None)
    m.add_argument("--header-only", action="store_true", help="skip reading samples for the finite check")
    m.set_defaults(func=cmd_manifest)

    r = sub.add_parser("run", help="transcribe (resumable)")
    _add_data_args(r)
    r.add_argument("--model", choices=list(MODELS), required=True)
    r.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    r.add_argument("--output", type=Path, default=None)
    r.add_argument("--pilot-per-cell", type=int, default=None,
                   help="dev pilot: N utterances in every (condition, noise type, SNR) cell")
    r.add_argument("--revision", default="main", help="Hugging Face model revision (branch, tag or commit)")
    r.add_argument("--spelling-mapping", type=Path, default=None,
                   help="optional Whisper normalizer.json (British->American spelling map)")
    r.add_argument("--warmup", type=int, default=2)
    r.add_argument("--confirm-test-run", action="store_true",
                   help="required for --split test; confirms development decisions are frozen")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("summarize", help="corpus-level WER / CER / RTF tables")
    s.add_argument("--predictions", type=Path, nargs="+", required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--require-complete", action="store_true")
    s.set_defaults(func=cmd_summarize)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except ValidationError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc


if __name__ == "__main__":
    main()
