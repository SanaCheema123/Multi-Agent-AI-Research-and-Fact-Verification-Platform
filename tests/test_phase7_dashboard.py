from pathlib import Path
from zipfile import ZipFile

import pytest
from streamlit.testing.v1 import AppTest

from app.phase7_results import FILES, RESULT, load_phase7, validate_export

ROOT = Path(__file__).resolve().parents[1]


def test_phase7_artifact_preserves_bytes_and_recomputes():
    folder = ROOT / "results/phase7_gpu"
    data = load_phase7(folder)
    with ZipFile(ROOT / "phase7_gpu_evaluation_results.zip") as archive:
        assert archive.testzip() is None
        raw = {name: archive.read(name) for name in FILES}
    assert all(blob == (folder / name).read_bytes() for name, blob in raw.items())
    combined = "normalized_context_dedup"
    assert data["metrics"][combined]["authored_robustness"]["accuracy"] == 14 / 16
    assert data["paired"][combined]["authored_robustness"]["baseline_opposing_lost_by_method"] == ["R13"]
    raw[RESULT] += b" "
    with pytest.raises(ValueError, match="checksum"):
        validate_export(raw)


def test_phase7_view_renders_with_model_loaders_blocked(monkeypatch):
    from src.retrieval import search
    from src.verification import nli

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Unexpected model load")

    monkeypatch.setattr(search, "_load_embedder", forbidden)
    monkeypatch.setattr(search, "_load_reranker", forbidden)
    monkeypatch.setattr(nli, "_load_model", forbidden)
    ui = AppTest.from_file(str(ROOT / "app/app.py")).run()
    ui.radio(key="navigation").set_value("Evaluation").run()
    next(radio for radio in ui.radio if radio.label == "Evaluation view").set_value(
        "Phase 7 Evidence Processing Experiments"
    ).run()
    assert not ui.exception and len(ui.get("plotly_chart")) == 2
    ui.selectbox[0].select("Authored robustness").run()
    ui.selectbox[1].select("Normalized context + deduplication").run()
    ui.selectbox[2].select("R06").run()
    assert not ui.exception and len(ui.get("download_button")) == 1
    assert "87.50%" in ui.dataframe[0].value["Accuracy"].tolist()
    assert ui.dataframe[2].value.iloc[:, 1:].to_numpy().sum() == 16
    assert any("daily_mass_dose" in frame.value.to_string() for frame in ui.dataframe)
