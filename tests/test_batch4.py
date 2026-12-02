import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.experiments import load_experiment, load_production


def create_manifest(tmp_path, **updates):
    (tmp_path / "original.json").write_text("{}", encoding="utf-8")
    file = tmp_path / "example.experiment.json"
    payload = {
        "schema_version": 1, "name": "Fixture", "model": "Fixture model", "dataset": "Example",
        "split": "dev", "condition": "external_gold", "retrieval": "none", "aggregation": "pair",
        "n": 2, "labels": ["SUPPORTED", "REFUTED"], "accuracy": .5, "macro_f1": 1 / 3,
        "matrix": [[1, 0], [1, 0]], "source_files": ["original.json"],
    }
    file.write_text(json.dumps({**payload, **updates}), encoding="utf-8")
    return file


def test_experiment_recomputes_from_predictions(tmp_path):
    path = create_manifest(tmp_path, predictions="pred.csv")
    (tmp_path / "pred.csv").write_text("gold_verdict,predicted_verdict\nSUPPORTED,SUPPORTED\nREFUTED,SUPPORTED\n")
    result = load_experiment(path)
    assert not result.error
    assert result.data["status"] == "Metrics recomputed from predictions"
    assert result.data["classes"][1]["recall"] == 0
    assert result.data["epochs"] == []


@pytest.mark.parametrize("changes", [
    {"schema_version": 2}, {"n": 3}, {"accuracy": 91.42}, {"accuracy": True}, {"macro_f1": .9},
    {"matrix": [[True, 0], [1, 0]]}, {"labels": ["SUPPORTED", "SUPPORTED"]},
    {"source_files": ["missing.json"]}, {"predictions": "../outside.csv"},
])
def test_experiment_rejects_incomplete_or_conflicting_records(tmp_path, changes):
    assert load_experiment(create_manifest(tmp_path, **changes)).error


def test_missing_optional_records_stay_unavailable(tmp_path):
    assert load_experiment(tmp_path / "missing.experiment.json").error
    result = load_experiment(create_manifest(tmp_path, matrix=None, macro_f1=None))
    assert result.data["classes"] is None and result.data["macro_f1"] is None


def test_predictions_must_agree_with_saved_confusion_matrix(tmp_path):
    path = create_manifest(tmp_path, predictions="pred.csv")
    (tmp_path / "pred.csv").write_text("gold_verdict,predicted_verdict\nSUPPORTED,SUPPORTED\nREFUTED,REFUTED\n")
    assert load_experiment(path).error


def test_production_artifact_recomputes():
    root = Path(__file__).resolve().parents[1]
    result = load_production(root / "results/e2e_final_heldout.json")
    assert not result.error
    assert result.data["verification_status"] == "Recomputed from saved predictions"
    assert result.data["evaluated_claims"] == 90


def test_evaluation_view_renders_without_model_loads(monkeypatch):
    from src.retrieval import search
    from src.verification import nli
    def forbidden(*args, **kwargs):
        raise AssertionError("Evaluation tried to load an inference model.")
    monkeypatch.setattr(search, "_load_embedder", forbidden)
    monkeypatch.setattr(search, "_load_reranker", forbidden)
    monkeypatch.setattr(nli, "_load_model", forbidden)
    root = Path(__file__).resolve().parents[1]
    ui = AppTest.from_file(str(root / "app/app.py")).run()
    ui.radio(key="navigation").set_value("Evaluation").run()
    assert not ui.exception
    assert "62.22%" in [metric.value for metric in ui.metric]
    assert ui.get("download_button")
    view = next(radio for radio in ui.radio if radio.label == "Evaluation view")
    view.set_value("Colab experiments").run()
    assert not ui.exception and ui.subheader[0].value == "Configuration A experiments"
    assert [metric.value for metric in ui.metric] == ["80.32%", "0.6476"]
    assert len(ui.get("plotly_chart")) == 4
    assert len(ui.dataframe) == 4
    assert "91.42%" in ui.dataframe[0].value["Accuracy"].tolist()
    details = ui.selectbox[0]
    for choice in details.options:
        ui.selectbox[0].select(choice).run()
        assert not ui.exception
        assert len(ui.get("plotly_chart")) == 4
        matrix = ui.dataframe[1].value
        assert list(matrix.columns) == ["Actual", "SUPPORTED", "NEI", "REFUTED"]
        assert matrix.iloc[:, 1:].to_numpy().sum() in {138, 139, 260, 298, 338}
        assert len(ui.dataframe[2].value) == 3
    assert "69.09%" in ui.dataframe[3].value["NEI recall"].tolist()
    next(radio for radio in ui.radio if radio.label == "Evaluation view").set_value("Performance and limitations").run()
    assert not ui.exception
    assert any(item.value == "Windows CPU benchmark" for item in ui.subheader)


def test_performance_view_marks_challenge_unavailable():
    root = Path(__file__).resolve().parents[1]
    ui = AppTest.from_file(str(root / "app/app.py")).run()
    ui.radio(key="navigation").set_value("Evaluation").run()
    next(radio for radio in ui.radio if radio.label == "Evaluation view").set_value(
        "Performance and limitations"
    ).run()
    assert not ui.exception
    assert any("20-case challenge is unavailable for artifact verification" in item.value for item in ui.caption)
    assert all("small manually designed challenge set" not in item.value for item in ui.markdown)
