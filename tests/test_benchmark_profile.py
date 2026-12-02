"""Check the graph's evaluation profile without loading models."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src import config
from src.agents.graph import _initial_state
from src.report import render_report


def test_benchmark_profile_is_recorded_without_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "custom-results"
    settings = config.Settings(gemini_api_key="fixture-secret", retrieval_pool_size=100, results_dir=results)
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    results.mkdir()
    (results / "thresholds.json").write_text(json.dumps({
        "split": "train", "support_threshold": .4, "refute_threshold": .9,
    }), encoding="utf-8")
    effective = config.load_benchmark_settings()
    state = _initial_state("Question", effective)
    assert state.verification_profile.model_dump() == {
        "reranker": config.BENCHMARK_RERANKER,
        "nli_model": settings.nli_model_name, "pool_size": 100,
        "support_threshold": .4, "refute_threshold": .9,
    }
    assert effective.reranker_model_revision == config.BENCHMARK_RERANKER_REVISION
    assert "fixture-secret" not in state.model_dump_json()
    assert "Effective verification profile" in render_report(state)


def test_benchmark_profile_requires_thresholds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "load_settings", config.Settings)
    with pytest.raises(ValueError, match="valid TRAIN cutoffs"):
        config.load_benchmark_settings()


def test_model_revisions_require_immutable_commit_ids() -> None:
    with pytest.raises(ValidationError):
        config.Settings(embedding_model_revision="main")
