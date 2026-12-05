"""Explore the team's saved ASR experiment. Run with streamlit run app.py."""
from pathlib import Path
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from asr_evaluation import analyze_results as analysis
from asr_evaluation import evaluate_asr as evaluation

ROOT = Path(__file__).resolve().parent
MODEL_LABELS = analysis.MODEL_LABELS
CONDITION_LABELS = analysis.CONDITION_LABELS

st.set_page_config(page_title="Speech under noise", page_icon="🎧", layout="wide")


@st.cache_data
def load_results(split):
    predictions, _ = analysis.load_split(ROOT / "results/asr", split)
    return predictions, evaluation.summarize(predictions)


st.title("Speech under noise")
st.write("Compare Whisper Small and Wav2Vec2 on the same LibriSpeech recordings with MUSAN background noise.")
split = st.sidebar.selectbox("Dataset", ["test", "dev"], key="dataset", format_func=lambda s: {"test": "Test · 300 utterances", "dev": "Development · 100 utterances"}[s])
audio_root = Path(st.sidebar.text_input("Audio project folder", value=os.environ.get("ASR_AUDIO_ROOT", str(ROOT)))).expanduser()
st.sidebar.caption("Choose the folder containing data/raw, data/prepared and data/denoised for audio playback.")
try:
    predictions, summary = load_results(split)
except (ValueError, FileNotFoundError, KeyError) as error:
    st.error(f"Cannot load validated results: {error}")
    st.stop()

st.caption(f"{predictions['utt_id'].nunique()} utterances · {len(predictions):,} saved predictions · 3 noise types · 20, 10 and 0 dB SNR")
overview, explorer, methods = st.tabs(["Results", "Listen & compare", "Methods & downloads"])

with overview:
    metric = st.radio("Metric", ["wer", "cer"], key="metric", horizontal=True, format_func=str.upper)
    overall = summary[(summary.level == "condition") | ((summary.condition == "clean") & (summary.level == "cell"))].copy()
    overall["Model"] = overall.model.map(MODEL_LABELS)
    overall["Condition"] = overall.condition.map(CONDITION_LABELS)
    overall["Error rate (%)"] = overall[metric] * 100
    st.plotly_chart(px.bar(overall, x="Condition", y="Error rate (%)", color="Model", barmode="group", category_orders={"Condition": ["Clean", "Noisy", "Denoised noisy"]}), width="stretch")
    st.caption("Lower error rates are better. Rates sum all edits and divide by the total reference length in each group.")
    noise = st.selectbox("Noise type", list(evaluation.NOISE_TYPES), format_func=lambda n: analysis.NOISE_LABELS[n])
    cells = summary[(summary.level == "cell") & (summary.noise_type == noise)].copy()
    cells["SNR (dB)"] = pd.to_numeric(cells.snr_db)
    cells["Model"] = cells.model.map(MODEL_LABELS)
    cells["Condition"] = cells.condition.map(CONDITION_LABELS)
    cells["Error rate (%)"] = cells[metric] * 100
    st.plotly_chart(px.line(cells, x="SNR (dB)", y="Error rate (%)", color="Model", line_dash="Condition", markers=True), width="stretch")
    st.caption("Lower SNR means louder background noise relative to speech. Each point uses the same utterances.")
    paired = cells.pivot(index=["Model", "SNR (dB)"], columns="condition", values=metric).reset_index()
    paired["Change (percentage points)"] = 100 * (paired.denoised_noisy - paired.noisy)
    st.plotly_chart(px.bar(paired, x="SNR (dB)", y="Change (percentage points)", color="Model", barmode="group", title="Effect of denoising"), width="stretch")
    st.caption("Negative change means denoising reduced errors. These charts show point estimates. Paired 95% confidence intervals are available below.")
    st.dataframe(overall[["Model", "Condition", "n_records", "wer", "cer", "rtf"]], hide_index=True, column_config={"wer": st.column_config.NumberColumn("WER", format="percent"), "cer": st.column_config.NumberColumn("CER", format="percent"), "rtf": st.column_config.NumberColumn("RTF", format="%.4f")})
    st.caption("RTF is inference seconds per audio second, measured on Simba’s NVIDIA A10G GPU. Values below 1 indicate faster than real time.")

with explorer:
    utterance = st.selectbox("Utterance", sorted(predictions.utt_id.unique()), key="utterance")
    example_noise = st.selectbox("Background", list(evaluation.NOISE_TYPES), key="background", format_func=lambda n: analysis.NOISE_LABELS[n])
    snr = st.select_slider("SNR (dB)", options=[0, 10, 20], value=0)
    clip = predictions[predictions.utt_id == utterance]
    st.write("**Correct transcript**")
    st.write(clip.iloc[0].reference_raw)
    st.caption("Model outputs below are the saved experiment predictions for this exact recording.")
    for condition in evaluation.CONDITIONS:
        st.subheader(CONDITION_LABELS[condition])
        rows = clip[clip.condition == condition]
        if condition != "clean":
            rows = rows[(rows.noise_type == example_noise) & (rows.snr_db == snr)]
        audio_path = audio_root / rows.iloc[0].audio_path
        if audio_path.is_file():
            st.audio(str(audio_path), format="audio/flac" if audio_path.suffix == ".flac" else "audio/wav")
        else:
            st.info("Audio file is missing from the selected folder. Attach the team’s audio dataset to enable playback.")
            st.caption(rows.iloc[0].audio_path)
        for column, model in zip(st.columns(2), analysis.MODELS):
            row = rows[rows.model == model].iloc[0]
            word_errors = row.substitutions + row.deletions + row.insertions
            char_errors = row.char_substitutions + row.char_deletions + row.char_insertions
            with column:
                st.write(f"**{MODEL_LABELS[model]}**")
                st.write(row.hypothesis_raw or "(empty transcript)")
                st.metric("WER", f"{100 * word_errors / row.ref_words:.2f}%")
                st.metric("CER", f"{100 * char_errors / row.ref_chars:.2f}%")
                st.caption(f"Word edits · {row.substitutions} substitutions · {row.deletions} deletions · {row.insertions} insertions")
                with st.expander("Scored text"):
                    st.write("Reference", row.reference_norm)
                    st.write("Prediction", row.hypothesis_norm)
    st.download_button("Download this utterance’s predictions", clip.to_csv(index=False), file_name=f"{split}_{utterance}.csv", mime="text/csv")

with methods:
    st.write("Each model transcribed 100 development and 300 test utterances. Every utterance has one clean version, nine noisy versions and nine denoised noisy versions. Test results provide the final comparison.")
    st.write("WER = (word substitutions + deletions + insertions) / reference words. CER uses character edits, including spaces. Both models use the same saved English text normalization. Insertions can make an error rate exceed 100%.")
    st.write("Audio cleanup uses spectral gating. Model predictions and timings were generated by the team’s ASR pipeline. The demo displays those saved results.")
    st.write("Uncertainty uses a paired bootstrap over utterances with 2,000 replicates. Cell comparisons are exploratory. The experiment uses digitally mixed read English speech, one denoiser and one GPU setup.")
    for name, path in [("Current summary", ROOT / f"results/asr/{split}/summary.csv"), ("All final metrics", ROOT / "reports/asr/final_metrics.csv"), ("95% confidence intervals", ROOT / "reports/asr/confidence_intervals.csv"), ("Final analysis", ROOT / "reports/asr/final_results.md")]:
        st.download_button(f"Download {name.lower()}", path.read_bytes(), file_name=path.name)
    intervals = pd.read_csv(ROOT / "reports/asr/confidence_intervals.csv", keep_default_na=False)
    st.dataframe(intervals[intervals.split == split], hide_index=True)
