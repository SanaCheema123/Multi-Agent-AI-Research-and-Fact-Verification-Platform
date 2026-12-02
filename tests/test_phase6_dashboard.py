from pathlib import Path
from zipfile import ZipFile

import pytest
from streamlit.testing.v1 import AppTest

from app.phase6_results import FILES, load_export, validate_export

ROOT = Path(__file__).resolve().parents[1]


def test_phase6_saved_predictions_and_archive_agree():
    folder = ROOT / "results/phase6_gpu"
    result = load_export(folder)
    with ZipFile(ROOT / "phase6_gpu_evaluation_results.zip") as archive:
        assert archive.testzip() is None
        raw = {name: archive.read(name) for name in FILES}
    assert all(raw[name] == (folder / name).read_bytes() for name in FILES)
    assert result["metrics"]["context_dedup"]["source_train_pairs"]["accuracy"] == pytest.approx(22 / 30)
    assert result["performance"]["context_dedup"]["forwards"] == 97
    assert len(result["ablations"]) == 21
    raw["run.log"] += b"unexpected"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        validate_export(raw)


def test_phase6_dashboard_renders_without_inference(monkeypatch):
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
        "Phase 6 Evidence Processing Experiments"
    ).run()
    assert not ui.exception
    assert len(ui.get("plotly_chart")) == 2
    assert len(ui.dataframe[-1].value) == 21
    assert len(ui.get("download_button")) == 1
    ui.selectbox[0].select("Source-TRAIN pairs").run()
    ui.selectbox[1].select("Context + deduplication").run()
    assert not ui.exception
    assert "73.33%" in ui.dataframe[0].value["Accuracy"].tolist()
    assert ui.dataframe[2].value.iloc[:, 1:].to_numpy().sum() == 30
