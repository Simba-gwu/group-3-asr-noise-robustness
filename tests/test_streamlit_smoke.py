"""Dashboard smoke checks using committed predictions and temporary audio files."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("split", ["test", "dev"])
def test_dashboard_views_and_controls(split, tmp_path, monkeypatch):
    """All three views render, including when local datasets are absent."""
    monkeypatch.setenv("ASR_AUDIO_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.selectbox(key="dataset").set_value(split).run()
    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs] == [
        "Results", "Listen & compare", "Methods & downloads"
    ]
    assert len(app.get("plotly_chart")) == 3
    summary = app.dataframe[0].value
    assert len(summary) == 6
    assert {"wer", "cer", "rtf"}.issubset(summary.columns)
    assert set(summary.Condition) == {"Clean", "Noisy", "Denoised noisy"}
    assert len(app.metric) == 12
    assert len(app.get("download_button")) == 5
    assert not app.dataframe[1].value.empty
    assert set(app.dataframe[1].value.split) == {split}
    assert len(app.info) == 3

    app.radio(key="metric").set_value("cer").run()
    app.selectbox(key="background").set_value("music").run()
    app.select_slider[0].set_value(20).run()
    assert not app.exception
    assert not app.error
    assert len(app.get("plotly_chart")) == 3
    assert len(app.metric) == 12


def test_audio_players_load_matching_files(tmp_path, monkeypatch):
    """Small temporary fixtures exercise all three audio path branches."""
    predictions = pd.read_csv(
        ROOT / "results/asr/test/predictions_whisper-small.csv",
        keep_default_na=False,
    )
    utterance = sorted(predictions.utt_id.unique())[0]
    selected = predictions[
        (predictions.utt_id == utterance)
        & (
            (predictions.condition == "clean")
            | ((predictions.noise_type == "speech") & (predictions.snr_db == "0"))
        )
    ]
    assert len(selected) == 3
    for relative_path in selected.audio_path:
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.zeros(1600, dtype=np.float32), 16000)

    monkeypatch.setenv("ASR_AUDIO_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert not app.error
    assert len(app.get("audio")) == 3
    assert not app.info
