"""
Denoised-clean control: does denoising by itself distort clean speech?

The proposal's fourth condition. Each model's transcripts of the denoised *clean* recordings
are compared with its transcripts of the original clean recordings, utterance by utterance.
If denoising were harmless, WER(denoised_clean) - WER(clean) would be about 0; a positive change
means the denoiser removes or distorts speech even when there is no noise to remove.

Inputs (per split and model), all produced by evaluate_asr:
  results/asr/{split}/predictions_{model}.csv                 main run; only its clean rows are used
  results/asr/{split}/predictions_{model}_denoised_clean.csv  control run (--conditions denoised_clean)
  and the run_info.json next to each file.

The control is only comparable if it was run with exactly the same model revision, decoding,
text normalizer and hardware as the main run, so all of that is checked before anything is computed.

Outputs (reports/asr/):
  denoised_clean_control.csv  WER / CER for clean and denoised clean, the change, and paired bootstrap CIs
  denoised_clean_control.md   short write-up with the test-set numbers and the utterances hurt most

Uncertainty uses the same paired bootstrap as analyze_results (utterances resampled with replacement,
same seed and replicate count), applied to both conditions at once.

Run from the project root:
  python -m asr_evaluation.denoised_clean_control
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from asr_evaluation import analyze_results as an
from asr_evaluation import evaluate_asr as ev

CONTROL = "denoised_clean"
METRICS = {"wer": ("w_err", "ref_words"), "cer": ("c_err", "ref_chars")}
RUN_MATCH_FIELDS = ("model_id", "resolved_commit", "decoding", "normalizer_id", "device", "dtype", "device_name",
                    "split", "selection", "sample_rate")


def control_path(results_dir: Path, split: str, model: str) -> Path:
    return Path(results_dir) / split / f"predictions_{model}_{CONTROL}.csv"


def _run_config(pred_path: Path) -> dict:
    path = ev.run_info_path(pred_path)
    if not path.is_file():
        ev._fail(f"{path} is missing; cannot verify how {pred_path} was produced")
    return json.loads(path.read_text())["config"]


def load_pair(results_dir: Path, split: str, model: str) -> pd.DataFrame:
    """Clean rows of the main run plus the control rows, checked to be a fair paired comparison."""
    main_path, ctrl_path = an.prediction_path(results_dir, split, model), control_path(results_dir, split, model)
    missing = [str(p) for p in (main_path, ctrl_path) if not p.is_file()]
    if missing:
        ev._fail(f"Missing prediction files for {model}/{split}", missing)

    main_cfg, ctrl_cfg = _run_config(main_path), _run_config(ctrl_path)
    if ctrl_cfg.get("conditions") != [CONTROL]:
        ev._fail(f"{ctrl_path}: run_info conditions are {ctrl_cfg.get('conditions')}, expected [{CONTROL!r}]")
    if ctrl_cfg.get("selection") != "full":
        ev._fail(f"{ctrl_path}: selection is {ctrl_cfg.get('selection')!r}; pilots cannot be used as the control")
    changed = {k: (main_cfg.get(k), ctrl_cfg.get(k)) for k in RUN_MATCH_FIELDS if main_cfg.get(k) != ctrl_cfg.get(k)}
    if changed:
        ev._fail(f"The control run for {model}/{split} used different settings from the main run, so the two "
                 f"are not comparable (main, control)", [f"{k}: {v}" for k, v in changed.items()])

    # load_predictions also rejects duplicates and mixed normalizers / hardware across the two files.
    pred = ev.load_predictions([main_path, ctrl_path])
    pred = pred[pred["condition"].isin(["clean", CONTROL])]
    n = ev.EXPECTED_UTTERANCES[split]
    counts = pred["condition"].value_counts()
    if counts.get("clean", 0) != n or counts.get(CONTROL, 0) != n:
        ev._fail(f"{model}/{split}: expected {n} clean and {n} {CONTROL} records, found {counts.to_dict()}")
    by_cond = {c: set(g["utt_id"]) for c, g in pred.groupby("condition")}
    if by_cond["clean"] != by_cond[CONTROL]:
        ev._fail(f"{model}/{split}: clean and {CONTROL} cover different utterances",
                 sorted(by_cond["clean"] ^ by_cond[CONTROL]))
    refs = pred.groupby("utt_id")["reference_norm"].nunique()
    if (refs > 1).any():
        ev._fail(f"{model}/{split}: normalized references differ between conditions", refs[refs > 1].index)
    return pred


def per_utterance(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per utterance with word / character errors under both conditions."""
    df = pred.assign(w_err=pred.substitutions + pred.deletions + pred.insertions,
                     c_err=pred.char_substitutions + pred.char_deletions + pred.char_insertions)
    wide = df.pivot(index="utt_id", columns="condition",
                    values=["w_err", "c_err", "ref_words", "ref_chars",
                            "substitutions", "deletions", "insertions", "hypothesis_raw"])
    wide.columns = [f"{q}_{c}" for q, c in wide.columns]
    wide["reference_raw"] = df.drop_duplicates("utt_id").set_index("utt_id")["reference_raw"]
    return wide.sort_index()


def compare(pred: pd.DataFrame, split: str, model: str, n_boot: int, seed: int) -> list[dict]:
    u = per_utterance(pred)
    weights = an.bootstrap_weights(len(u), n_boot, seed)  # same draws as analyze_results for this split
    rows = []
    for metric, (err, ref) in METRICS.items():
        den = u[f"{ref}_clean"].to_numpy(float)  # identical references in both conditions
        rates, reps = {}, {}
        for cond in ("clean", CONTROL):
            num = u[f"{err}_{cond}"].to_numpy(float)
            rates[cond] = num.sum() / den.sum()
            reps[cond] = (weights @ num) / (weights @ den)
        change_reps = reps[CONTROL] - reps["clean"]
        lo, hi = an.percentile_ci(change_reps)
        base = {"split": split, "model": model, "metric": metric, "n_utterances": len(u)}
        for cond in ("clean", CONTROL):
            clo, chi = an.percentile_ci(reps[cond])
            rows.append({**base, "estimand": "rate", "condition": cond,
                         "estimate": rates[cond], "ci_low": clo, "ci_high": chi})
        rows.append({**base, "estimand": "change_abs", "condition": f"{CONTROL} vs clean",
                     "estimate": rates[CONTROL] - rates["clean"], "ci_low": lo, "ci_high": hi,
                     "ci_excludes_zero": bool(lo > 0 or hi < 0)})
        if metric == "wer":
            diff = u[f"w_err_{CONTROL}"] - u["w_err_clean"]
            for kind in ("substitutions", "deletions", "insertions"):
                rows.append({**base, "estimand": f"{kind}_total", "condition": "clean",
                             "estimate": int(u[f"{kind}_clean"].sum())})
                rows.append({**base, "estimand": f"{kind}_total", "condition": CONTROL,
                             "estimate": int(u[f"{kind}_{CONTROL}"].sum())})
            for label, mask in (("utterances_worse", diff > 0), ("utterances_better", diff < 0),
                                ("utterances_unchanged", diff == 0)):
                rows.append({**base, "estimand": label, "condition": f"{CONTROL} vs clean",
                             "estimate": int(mask.sum())})
    return rows


def worst_utterances(pred: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    u = per_utterance(pred)
    u["extra_word_errors"] = u[f"w_err_{CONTROL}"] - u["w_err_clean"]
    return u.sort_values(["extra_word_errors", "ref_words_clean"], ascending=[False, True]).head(k)


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _pp(x: float) -> str:
    return f"{100 * x:+.2f} pp"


def write_markdown(results: pd.DataFrame, worst: dict[str, pd.DataFrame], path: Path,
                   n_boot: int, seed: int) -> None:
    lines = ["# Denoised-clean control", "",
             "Does the denoiser (noisereduce spectral gating, same settings as the denoised-noisy condition) "
             "hurt recognition when there is no noise? Each model transcribed the denoised version of every "
             "clean recording; the table compares it with the original clean recording on the same utterances.",
             "", f"95% intervals: paired bootstrap over utterances, {n_boot:,} replicates, seed {seed}. "
             "Change = denoised clean - clean, in percentage points (pp); positive means denoising hurt.", ""]
    for split in ("test", "dev"):
        s = results[results.split == split]
        if s.empty:
            continue
        role = "main result" if split == "test" else "consistency check only"
        lines += [f"## {split.capitalize()} set ({role})", "",
                  "| Model | Metric | Clean | Denoised clean | Change [95% CI] | Utterances worse / better / same |",
                  "|---|---|---|---|---|---|"]
        for model in an.MODELS:
            for metric in METRICS:
                m = s[(s.model == model) & (s.metric == metric)]
                if m.empty:
                    continue
                rate = m[m.estimand == "rate"].set_index("condition")["estimate"]
                ch = m[m.estimand == "change_abs"].iloc[0]
                counts = s[(s.model == model) & (s.metric == "wer") & s.estimand.str.startswith("utterances_")]
                counts = counts.set_index("estimand")["estimate"]
                wbs = (f"{int(counts['utterances_worse'])} / {int(counts['utterances_better'])} / "
                       f"{int(counts['utterances_unchanged'])}" if metric == "wer" else "")
                lines.append(f"| {an.MODEL_LABELS[model]} | {metric.upper()} | {_pct(rate['clean'])} | "
                             f"{_pct(rate[CONTROL])} | {_pp(ch.estimate)} [{_pp(ch.ci_low)}, {_pp(ch.ci_high)}] | "
                             f"{wbs} |")
        lines.append("")
    if worst:
        lines += ["## Test utterances most affected by denoising", "",
                  "Listen to these first: `data/raw/...` (clean) against `data/denoised/clean/test/<utt_id>.wav`.", ""]
        for model, w in worst.items():
            lines += [f"**{an.MODEL_LABELS[model]}**", "", "| Utterance | Extra word errors | Clean transcript | "
                      "Denoised clean transcript |", "|---|---|---|---|"]
            for utt, r in w.iterrows():
                clean_h = str(r["hypothesis_raw_clean"]).replace("|", "/")
                den_h = str(r[f"hypothesis_raw_{CONTROL}"]).replace("|", "/")
                lines.append(f"| `{utt}` | {int(r.extra_word_errors):+d} | {clean_h} | {den_h} |")
            lines.append("")
    path.write_text("\n".join(lines))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("results/asr"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/asr"))
    p.add_argument("--splits", nargs="+", choices=ev.SPLITS, default=list(ev.SPLITS))
    p.add_argument("--n-boot", type=int, default=an.DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=an.DEFAULT_SEED)
    args = p.parse_args(argv)
    try:
        rows, worst = [], {}
        for split in args.splits:
            for model in an.MODELS:
                pred = load_pair(args.results_dir, split, model)
                rows += compare(pred, split, model, args.n_boot, args.seed)
                if split == "test":
                    worst[model] = worst_utterances(pred)
    except ev.ValidationError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc
    results = pd.DataFrame(rows)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.reports_dir / "denoised_clean_control.csv", index=False)
    write_markdown(results, worst, args.reports_dir / "denoised_clean_control.md", args.n_boot, args.seed)
    view = results[results.estimand.isin(["rate", "change_abs"])]
    with pd.option_context("display.width", 200):
        print(view[["split", "model", "metric", "estimand", "condition", "estimate", "ci_low", "ci_high"]]
              .round(4).to_string(index=False))
    print(f"written to {args.reports_dir / 'denoised_clean_control.csv'} and .md")


if __name__ == "__main__":
    main()
