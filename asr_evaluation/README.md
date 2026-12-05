# ASR evaluation: Whisper-small vs Wav2Vec2 under noise

This module measures how two pretrained speech recognition models handle background noise,
and whether denoising helps. It uses the audio built by `prepare_data.py` (LibriSpeech + MUSAN)
and `audio_processing/` (noisereduce), and does not change either.

**Final results:** [reports/asr/final_results.md](../reports/asr/final_results.md)
(test-set findings, figures and 95% confidence intervals; see [Final analysis](#4-final-analysis) to regenerate it).

## Experiment design

Each model transcribes every utterance in three conditions:

| Condition | Audio | Source column |
|---|---|---|
| `clean` | Original LibriSpeech recording | `clean_path` in `data/prepared/mixtures.csv` |
| `noisy` | Speech mixed with MUSAN noise | `path` in `data/prepared/mixtures.csv` |
| `denoised_noisy` | The noisy mixture after noisereduce | `output` in `data/denoised/denoised_metadata.csv` |

Noisy and denoised audio cover 3 noise types (`speech`, `music`, `noise`) × 3 SNRs (20, 10, 0 dB).
The same utterances appear in every condition, so the conditions can be compared utterance by utterance.

Denoised audio is matched to its mixture on `split`, `utt_id`, `noise_type` and `snr_db`. SNR values
are read as integers, so a metadata value of `20.0` matches `20`. Denoised paths are taken from
the `output` column and never rebuilt, so no path like `snr20.0` can appear. Each denoised path is
also checked against its keys.

Denoised clean audio (`data/denoised/clean/`) is **not** part of the main experiment above. It is
evaluated separately as the proposal's control condition; see [Denoised-clean control](#5-denoised-clean-control).

### Expected counts (per model)

| Split | Clean | Noisy | Denoised noisy | Total |
|---|---|---|---|---|
| Development (`dev`) | 100 | 900 | 900 | **1,900** |
| Test (`test`) | 300 | 2,700 | 2,700 | **5,700** |

If the counts are wrong, the manifest step stops with an error.

## Models

| Key | Checkpoint | Decoding |
|---|---|---|
| `whisper-small` | `openai/whisper-small` | English, transcription task, greedy (`num_beams=1`, no sampling, no temperature fallback), no timestamps |
| `wav2vec2-base-960h` | `facebook/wav2vec2-base-960h` | CTC argmax (greedy), no external language model |

Both models run in float32, one utterance at a time (batch size 1). All clips are under 30 s,
so Whisper never needs long-form decoding.

## Metrics

**Text normalization.** LibriSpeech references are uppercase with numbers spelled out. Whisper
writes punctuation, mixed case and digits. The same normalizer is applied to every reference and
to every hypothesis from both models: Whisper's `EnglishTextNormalizer` from `transformers`. It
lowercases the text, removes punctuation, expands contractions, standardizes numbers
("TWENTY FIVE" and "25" both become `25`) and removes filler words.

The normalizer's identity is stored with every result row. The summary refuses to combine
results produced with different normalizers.

Whisper's British-to-American spelling map is optional (`--spelling-mapping normalizer.json`).
By default it is not used. Decide this during development and keep it fixed for the test run.

**WER and CER** are corpus-level: substitutions, deletions and insertions are added up over all
utterances in a group, then divided by the total number of reference words (or characters,
including spaces). This is not an average of per-utterance error rates. WER can exceed 100%
when a model inserts many words.

**RTF** (real-time factor) = total inference seconds ÷ total audio seconds.
- The timed region is feature extraction, the model forward pass or generation, and decoding.
- Reading the audio file is not timed.
- On GPU, CUDA is synchronized before and after each timed call.
- Two untimed warm-up transcriptions run before timing starts.
- RTF depends on the hardware. Every result row records the device (`cpu` or `cuda:N`), the model
  dtype and the device name (GPU model, or CPU model when running on CPU).
- The summary **refuses** to use results for one model that mix devices, dtypes or device names,
  because their RTF would be meaningless. If the two models ran on different hardware, it prints a
  warning: their WER and CER can still be compared, but their RTFs cannot.

Results are reported by **model, split, condition, noise type and SNR**. There are also totals by
condition and noise type, condition and SNR, and condition overall.

## Outputs

| File | Contents |
|---|---|
| `data/asr/manifest_{split}.csv` | One row per evaluation record (not committed; `data/` is git-ignored) |
| `results/asr/{split}/predictions_{model}.csv` | One row per record: raw and normalized reference and hypothesis, word and character error counts, audio and inference seconds, device, dtype, device name |
| `results/asr/{split}/predictions_{model}.run_info.json` | The frozen run settings (see Resume behavior), plus library versions, git commit and the command for each session |
| `results/asr/{split}/summary.csv` | Corpus-level WER, CER and RTF with error counts, for every grouping level |
| `results/asr/pilot/dev/…` | The same files for pilot runs, kept apart from the full runs |

Record IDs look like `dev/clean/<utt_id>` or `dev/denoised_noisy/music/snr10/<utt_id>`.

## Resume behavior

- Each result row is written and flushed to disk as soon as it is finished.
- When a run is restarted, records already in the predictions file are skipped, so an interrupted
  run continues where it stopped.
- If a crash left a half-written last line, that line is removed and the record is run again.
- A predictions file that contains duplicated record IDs is rejected. Summaries also reject duplicates.
- Each predictions file has a `run_info.json` beside it that records the run's frozen settings.
  A restart is refused if any of these differ:
  - model and revision (requested revision and resolved commit), and decoding settings
  - text normalizer
  - split and selection (pilot size or full split)
  - conditions (order does not matter)
  - device (`cpu` or `cuda:N`; `cuda` and `auto` on a GPU machine both mean `cuda:0`)
  - model dtype
  - hardware (device name, e.g. the GPU model)

  To use new settings, write to a new `--output` file.
- A non-empty predictions file whose `run_info.json` is missing is refused. Its original settings
  are unknown, so no new run info is created for it. Restore the file or start a new `--output`.
- A `run_info.json` without a predictions file is allowed (a run can fail before its first record).
  It resumes only if its frozen settings match.

## How to run

From the project root, after `setup_pipeline.sh` has built `data/prepared/` and `data/denoised/`:

```bash
pip install -r requirements-asr.txt
python -m pytest tests/test_asr_evaluation.py               # offline; downloads nothing

python -m asr_evaluation.evaluate_asr manifest --split dev  # builds and checks every audio file
```

`run` options:

| Option | Purpose |
|---|---|
| `--model` | `whisper-small` or `wav2vec2-base-960h` |
| `--split` | `dev` or `test` |
| `--conditions` | Any of `clean noisy denoised_noisy` (default: all three) |
| `--device` | `auto`, `cpu`, `cuda` or `cuda:N`. Checked before any data or model is loaded: the run stops if CUDA is requested but unavailable or N is not an available GPU index |
| `--output` | Predictions CSV path |
| `--pilot-per-cell N` | Development pilot with N utterances per cell |
| `--revision` | Hugging Face model revision (branch, tag or commit) |
| `--spelling-mapping` | Optional Whisper spelling map for the normalizer |
| `--confirm-test-run` | Required for `--split test` |

### 1. Small development pilot

Checks the whole pipeline before spending GPU time:
- paths and audio checks
- model loading and decoding
- normalization (compare the raw and normalized columns by eye)
- timing, resume and the summary tables

```bash
python -m asr_evaluation.evaluate_asr run --model whisper-small      --split dev --pilot-per-cell 10
python -m asr_evaluation.evaluate_asr run --model wav2vec2-base-960h --split dev --pilot-per-cell 10
python -m asr_evaluation.evaluate_asr summarize \
    --predictions results/asr/pilot/dev/predictions_*_pilot10.csv \
    --output results/asr/pilot/dev/summary.csv
```

The pilot uses the same 10 dev utterances in every one of the 19 cells (1 clean + 9 noisy + 9
denoised), which is 190 records per model. The 10 utterances come from different speakers and
are chosen with a fixed seed, so the selection is the same every time. As a sanity check, clean
WER should be in the low single digits for both models.

### 2. Full development evaluation

All 100 dev utterances, 1,900 records per model:

```bash
python -m asr_evaluation.evaluate_asr run --model whisper-small      --split dev
python -m asr_evaluation.evaluate_asr run --model wav2vec2-base-960h --split dev
python -m asr_evaluation.evaluate_asr summarize \
    --predictions results/asr/dev/predictions_whisper-small.csv results/asr/dev/predictions_wav2vec2-base-960h.csv \
    --output results/asr/dev/summary.csv --require-complete
```

This is the only stage where evaluation decisions may change. Examples: the spelling map, the
model revision (pin `--revision` to the commit recorded in `run_info.json`), and how to handle
Whisper hallucinations at 0 dB.

**Once the development results have been reviewed, freeze every setting and write them down.**

### 3. Final test evaluation

Run this **only after development decisions are frozen**, once, with exactly the frozen settings.
The run command refuses the test split unless `--confirm-test-run` is passed. Test results must
never be used to change settings.

```bash
python -m asr_evaluation.evaluate_asr run --model whisper-small      --split test --confirm-test-run --revision <frozen-commit>
python -m asr_evaluation.evaluate_asr run --model wav2vec2-base-960h --split test --confirm-test-run --revision <frozen-commit>
python -m asr_evaluation.evaluate_asr summarize \
    --predictions results/asr/test/predictions_whisper-small.csv results/asr/test/predictions_wav2vec2-base-960h.csv \
    --output results/asr/test/summary.csv --require-complete
```

5,700 records per model. These are the numbers that go into the final report.

### 4. Final analysis

Once both models have complete dev and test predictions, build the report, tables and figures.
This step only reads the saved predictions and `run_info.json` files; it runs no model and
never changes `results/asr/`.

```bash
python -m asr_evaluation.analyze_results        # options: --n-boot 2000 --seed 6312 --reports-dir reports/asr
python -m pytest tests/                         # offline tests, including the analysis
```

Before computing anything, it checks that:
- both models have complete, paired results for both splits (1,900 dev and 5,700 test records each)
- every model, condition, noise type, SNR and utterance is present for both models
- the normalized references match between models
- each `run_info.json` matches its prediction rows (model, split, full selection, normalizer, device, dtype, GPU)

| Output (in `reports/asr/`) | Contents |
|---|---|
| `final_results.md` | The final report. The **test set gives the main conclusions**; the development set is used only to check consistency |
| `final_metrics.csv` | Corpus-level WER, CER, RTF and substitution / deletion / insertion counts for every grouping, both splits |
| `confidence_intervals.csv` | Paired bootstrap 95% CIs for WER and CER, absolute and relative denoising changes, Whisper − Wav2Vec2 differences, RTF and the speed ratio |
| `dev_test_comparison.csv` | Dev and test estimates side by side, with whether they point the same way and whether their intervals overlap |
| `figures/*.png` | Overall WER by condition, WER by SNR and noise type, denoising change, RTF comparison, dev vs test consistency |

**Confidence intervals** use a paired bootstrap: each of 2,000 replicates (seed 6312) resamples
utterance IDs with replacement. The same draw is applied to both models and to every condition,
noise type and SNR, so model differences and noisy-vs-denoised changes are compared on the same
utterances. The same seed always gives identical numbers.

### 5. Denoised-clean control

The proposal's fourth condition: each model transcribes the **denoised clean** recordings
(`audio_type == clean` in `denoised_metadata.csv`), which shows whether denoising by itself distorts speech.
If the denoiser were harmless, WER would not change between clean and denoised clean audio.

It runs as a separate condition, `denoised_clean`, written to its own file
(`predictions_{model}_denoised_clean.csv`), so the main predictions, their `run_info.json`, the summaries,
the final analysis and the dashboard are unchanged. The main experiment's `CONDITIONS` stay exactly
`clean`, `noisy`, `denoised_noisy`.

The control is only comparable with the clean condition if it uses the **same frozen settings** as the
main runs: model revision, decoding, normalizer (same `transformers` version), device, dtype and GPU.
`denoised_clean_control` checks all of these against the main `run_info.json` before computing anything.

```bash
python -m asr_evaluation.evaluate_asr manifest --split dev --conditions denoised_clean   # 100 records
python -m asr_evaluation.evaluate_asr manifest --split test --conditions denoised_clean  # 300 records

for split in dev test; do
  extra=""; [ "$split" = test ] && extra="--confirm-test-run"
  python -m asr_evaluation.evaluate_asr run --model whisper-small --split $split --conditions denoised_clean \
      --revision <whisper commit from the main run_info.json> $extra
  python -m asr_evaluation.evaluate_asr run --model wav2vec2-base-960h --split $split --conditions denoised_clean \
      --revision <wav2vec2 commit from the main run_info.json> $extra
done

python -m asr_evaluation.denoised_clean_control   # options: --n-boot 2000 --seed 6312 --reports-dir reports/asr
```

| Output (in `reports/asr/`) | Contents |
|---|---|
| `denoised_clean_control.csv` | WER and CER for clean and denoised clean per model and split, the change (denoised clean - clean) with a paired bootstrap 95% CI, substitution / deletion / insertion totals, and how many utterances got worse, better or stayed the same |
| `denoised_clean_control.md` | Short write-up of the same numbers, plus the test utterances whose WER increased most |

The bootstrap uses the same seed, replicate count and utterance resampling as `analyze_results`.
If the denoiser settings change (for example after the denoising-strength comparison), regenerate
`data/denoised/` and rerun this control with a new `--output`.
