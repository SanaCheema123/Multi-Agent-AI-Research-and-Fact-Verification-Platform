"""Exercise artifact loading and startup checks without Streamlit or models."""

import json
from pathlib import Path
from secrets import token_urlsafe

import pytest

from app.data_loaders import GOLD_FIELDS, RETRIEVAL_FIELDS, list_e2e_runs, load_json, load_predictions, startup_checks
from src import config


def test_load_valid_results_json(tmp_path: Path) -> None:
    path = tmp_path / "retrieval_no_rerank.json"
    metrics = {"evaluated_claims": 20, "recall@5": 0.85, "recall@10": 0.95, "recall@20": 1, "mrr": 0.84}
    path.write_text(json.dumps(metrics), encoding="utf-8")
    loaded = load_json(path, RETRIEVAL_FIELDS)
    assert loaded.data == metrics
    assert loaded.error is None


@pytest.mark.parametrize(
    ("content", "message"),
    [(None, "not found"), ("  ", "empty"), ("{", "malformed JSON"), ("{}", "missing key evaluated_claims")],
)
def test_invalid_results_json(tmp_path: Path, content: str | None, message: str) -> None:
    path = tmp_path / "retrieval_no_rerank.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    loaded = load_json(path, RETRIEVAL_FIELDS)
    assert loaded.data is None
    assert loaded.error and message in loaded.error


def test_reports_missing_nested_keys(tmp_path: Path) -> None:
    path = tmp_path / "nli_gold_zero_shot.json"
    path.write_text('{"evaluated_pairs": 10, "binary_logit_argmax": {}}', encoding="utf-8")
    result = load_json(path, GOLD_FIELDS)
    assert result.error and "missing key binary_logit_argmax.accuracy" in result.error


def test_lists_only_end_to_end_json_files(tmp_path: Path) -> None:
    for name in ("e2e_b.json", "e2e_a.json", "e2e_a_predictions.csv", "nli_gold_zero_shot.json"):
        (tmp_path / name).touch()
    (tmp_path / "e2e_directory.json").mkdir()
    assert list_e2e_runs(tmp_path) == [tmp_path / "e2e_a.json", tmp_path / "e2e_b.json"]


def test_startup_checks_missing_prerequisites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "load_settings", config.Settings)
    assert "TRAIN cutoffs" in startup_checks().blockers[0]


def test_startup_checks_only_return_presence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    credential = token_urlsafe()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY={credential}\n", encoding="utf-8")
    results = tmp_path / "results"
    results.mkdir()
    (results / "thresholds.json").write_text(
        '{"split":"train","support_threshold":0.4,"refute_threshold":0.9}', encoding="utf-8")
    status = startup_checks()
    assert status.provider == "gemini" and status.provider_issue is None
    assert credential not in repr(status)
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    assert startup_checks().provider_issue == "Set GEMINI_API_KEY to use Gemini."


def test_prediction_counts_use_actual_and_predicted_columns(tmp_path: Path) -> None:
    path = tmp_path / "e2e_a_predictions.csv"
    path.write_text("gold_verdict,predicted_verdict\nSUPPORTED,NEI\nSUPPORTED,REFUTED\n", encoding="utf-8")
    loaded = load_predictions(path)
    assert loaded.data is not None
    assert {row["Verdict"]: row["Count"] for row in loaded.data if row["Series"] == "Actual"} == {
        "SUPPORTED": 2, "REFUTED": 0, "NEI": 0,
    }
    assert {row["Verdict"]: row["Count"] for row in loaded.data if row["Series"] == "Predicted"} == {
        "SUPPORTED": 0, "REFUTED": 1, "NEI": 1,
    }


@pytest.mark.parametrize(
    ("content", "message"),
    [(None, "not found"), ("", "empty"), ("verdict\n", "missing columns"),
     ('gold_verdict,predicted_verdict\n"NEI', "could not be read as CSV")],
)
def test_invalid_predictions(tmp_path: Path, content: str | None, message: str) -> None:
    path = tmp_path / "e2e_a_predictions.csv"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = load_predictions(path)
    assert result.data is None
    assert result.error and message in result.error
