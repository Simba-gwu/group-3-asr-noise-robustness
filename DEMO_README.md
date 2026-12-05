# Evaluation and Streamlit demo

From the repository root, using Python 3.11 or newer, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py
```

The app validates the committed predictions using the existing analysis code. It offers test and development results, corpus WER/CER charts, denoising changes, timing summaries, paired transcript examples and CSV/report downloads. Each model uses the same recordings and normalized references.

For audio playback, copy the team's existing `data/` directory into the repository, or enter its parent folder in the app's Audio project folder field. Paths must match the `audio_path` column of the predictions. `ASR_AUDIO_ROOT` can also set the initial parent folder. The tables and transcripts work while audio files are absent.

For a presentation, open Results on the test split, compare overall WER, then select competing speech and inspect the SNR curve. Open Listen & compare and choose `1995-1826-0023`, competing speech and 0 dB to inspect the Whisper insertion outlier. Compare its clean, noisy and denoised outputs. Use another utterance for a typical example. Retain all recordings in aggregate scores.

Simba's ASR pipeline supplies the predictions, scoring and final report. This integration adds the interactive dashboard and reuses that validation and aggregation. The report documents confidence intervals and experimental limitations. Model inference is reproduced with the commands in `asr_evaluation/README.md`.

## Integration checks

The integration review passed all 74 existing tests. All 15,200 saved prediction rows were independently rescored with jiwer using their normalized transcripts, matching the stored word and character edit counts. Re-running the analysis with the existing 2,000-bootstrap configuration reproduced all three report CSVs and the report text exactly. Streamlit checks covered the initial view, WER/CER toggle, dev/test switches, noise/SNR selections, the insertion outlier, and audio path resolution. Audio widget checks used temporary synthetic files, which are excluded from this package. The original audio and model inference were unavailable for independent verification.

The dashboard integration is submitted in PR #3 from `srujitha-streamlit` into `main`. PR #2, which supplies the ASR predictions and analysis, has already been merged. Team members can review this branch and follow the setup commands above to run the dashboard. Audio is generated locally through the setup pipeline and stays outside git.

## Reproduce the dashboard smoke test

From the repository root with the Python environment activated, run

```bash
python -m pip install -r requirements-demo.txt pytest
python -m pytest tests/test_streamlit_smoke.py -q
```

Expected result is `3 passed`. These checks use Streamlit's `AppTest` to execute `app.py` with the committed predictions. They cover all three tabs, test and development results, charts, metrics, transcript controls, download controls, and the missing-audio messages. A separate check creates three temporary synthetic audio fixtures and verifies that the clean, noisy and denoised players load. The fixtures are automatically removed by pytest. The smoke test requires no dataset downloads or model inference. Listening quality and browser media playback are checked manually.
