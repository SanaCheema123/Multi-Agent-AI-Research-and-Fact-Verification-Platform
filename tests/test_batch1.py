from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from app import data_loaders
from src import config, llm_client, pipeline
from src.agents import graph
from src.citation import validator
from src.retrieval.search import load_chunk_metadata
from src.report.markdown import render_report
from src.schemas import ClaimResult, DraftState, Evidence, ReportState
from src.verification import nli


def passage(row: int) -> Evidence:
    return Evidence(evidence_id=f"chunk_{row}", chunk_id=row, doc_id=row, title="Study",
                    text="Study evidence.", sent_start=0, retrieval_score=0.8)


@pytest.mark.parametrize(("settings", "issue"), [
    (config.Settings(llm_provider="gemini"), "GEMINI_API_KEY"),
    (config.Settings(llm_provider="groq"), "GROQ_API_KEY"),
    (config.Settings(llm_provider="groq", groq_api_key="fixture"), None),
    (config.Settings(llm_provider="ollama"), None),
    (config.Settings(llm_provider="ollama", ollama_url="file:///model"), "Ollama endpoint"),
])
def test_provider_readiness(monkeypatch, settings, issue):
    monkeypatch.setattr(data_loaders, "load_benchmark_settings", lambda: settings)
    validate = Mock()
    monkeypatch.setattr(data_loaders, "_load_artifacts", validate)
    monkeypatch.setattr(data_loaders, "_cached_model", lambda *args, **kwargs: True)
    checks = data_loaders.startup_checks()
    assert checks.provider == settings.llm_provider
    assert (issue in checks.provider_issue) if issue else checks.provider_issue is None
    assert not checks.blockers and not checks.warnings
    validate.assert_called_once_with(settings.faiss_index_path, settings.chunks_path)


def test_readiness_blocks_missing_nli_and_corrupt_index_but_not_missing_reranker(monkeypatch):
    settings = config.Settings()
    monkeypatch.setattr(data_loaders, "load_benchmark_settings", lambda: settings)
    monkeypatch.setattr(data_loaders, "_load_artifacts", Mock(side_effect=ValueError("private value")))
    monkeypatch.setattr(data_loaders, "_cached_model",
                        lambda name, **kwargs: name == settings.embedding_model_name)
    checks = data_loaders.startup_checks()
    assert any("DeBERTa" in issue for issue in checks.blockers)
    assert any("FAISS index or SciFact metadata" in issue for issue in checks.blockers)
    assert any("FAISS order" in issue for issue in checks.warnings)
    assert "private value" not in repr(checks)


def test_local_cache_requires_weights_and_tokenizer(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assert not data_loaders._cached_model(str(tmp_path), "test-revision", safetensors=True)
    (tmp_path / "tokenizer.json").write_text("{}")
    assert data_loaders._cached_model(str(tmp_path), "test-revision", safetensors=True)


def test_sharded_cache_requires_every_shard(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"a":"part1","b":"part2"}}')
    (tmp_path / "part1").write_bytes(b"weights")
    assert not data_loaders._cached_model(str(tmp_path), "test-revision", safetensors=True)
    (tmp_path / "part2").write_bytes(b"weights")
    assert data_loaders._cached_model(str(tmp_path), "test-revision", safetensors=True)


def test_metadata_revalidated_after_replacement(tmp_path):
    path = tmp_path / "chunks.json"
    path.write_text("[" + passage(0).model_dump_json() + "]", encoding="utf-8")
    assert len(load_chunk_metadata(path)) == 1
    path.write_text('[{"chunk_id":0}]', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid source metadata"):
        load_chunk_metadata(path)


def test_llm_read_timeout_defaults_to_25_seconds():
    assert config.Settings().llm_read_timeout_seconds == 25


def test_ollama_read_timeout_defaults_to_120_seconds():
    assert config.Settings().ollama_read_timeout_seconds == 120


def test_llm_read_timeout_uses_environment(monkeypatch):
    monkeypatch.setenv("LLM_READ_TIMEOUT_SECONDS", "90")
    assert config.load_settings().llm_read_timeout_seconds == 90


def test_ollama_read_timeout_uses_provider_specific_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_READ_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("LLM_READ_TIMEOUT_SECONDS", "25")
    settings = config.load_settings()
    assert settings.ollama_read_timeout_seconds == 120
    assert settings.llm_read_timeout_seconds == 25


@pytest.mark.parametrize(("read_timeout", "expected_timeout"), [
    (25, (3, 25)),
    (90, (3, 90)),
])
def test_transport_retries_timeout_then_parses_response(
    monkeypatch, read_timeout, expected_timeout,
):
    response = Mock(status_code=200)
    response.json.return_value = {"response": '{"value": 1}'}
    post = Mock(side_effect=[requests.ReadTimeout("private data"), response])
    sleep = Mock()
    monkeypatch.setattr(llm_client.requests, "post", post)
    monkeypatch.setattr(llm_client, "sleep", sleep)
    settings = config.Settings(ollama_read_timeout_seconds=read_timeout)
    assert llm_client._generate("Question", None, True, settings) == '{"value": 1}'
    assert post.call_count == 2
    assert [call.kwargs["timeout"] for call in post.call_args_list] == [
        expected_timeout, expected_timeout,
    ]
    sleep.assert_called_once_with(1)


@pytest.mark.parametrize(("provider", "expected_timeout"), [
    ("ollama", (3, 120)),
    ("gemini", (3, 25)),
    ("groq", (3, 25)),
])
def test_provider_uses_its_own_read_timeout(monkeypatch, provider, expected_timeout):
    response = Mock(status_code=200)
    response.json.return_value = {
        "ollama": {"response": "ok"},
        "gemini": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
        "groq": {"choices": [{"message": {"content": "ok"}}]},
    }[provider]
    post = Mock(return_value=response)
    monkeypatch.setattr(llm_client.requests, "post", post)
    settings = config.Settings(
        llm_provider=provider,
        gemini_api_key="fixture" if provider == "gemini" else None,
        groq_api_key="fixture" if provider == "groq" else None,
        ollama_read_timeout_seconds=120,
        llm_read_timeout_seconds=25,
    )

    assert llm_client._generate("Question", None, False, settings) == "ok"
    assert post.call_args.kwargs["timeout"] == expected_timeout


@pytest.mark.parametrize(("settings", "envelope", "request_field"), [
    (config.Settings(llm_provider="groq", groq_api_key="fixture"),
     {"choices": [{"message": {"content": '{"value":1}'}}]}, "response_format"),
    (config.Settings(llm_provider="ollama"),
     {"response": '{"value":1}'}, "format"),
])
def test_provider_specific_json_requests(monkeypatch, settings, envelope, request_field):
    post = Mock(return_value=Mock(status_code=200))
    post.return_value.json.return_value = envelope
    monkeypatch.setattr(llm_client.requests, "post", post)
    assert llm_client._generate("Question", None, True, settings) == '{"value":1}'
    assert request_field in post.call_args.kwargs["json"]
    assert ("Authorization" in post.call_args.kwargs["headers"]) == (settings.llm_provider == "groq")


@pytest.mark.parametrize(("error", "attempts"), [
    (requests.ConnectionError("private data"), 3),
    (requests.exceptions.SSLError("private data"), 1),
])
def test_transport_failure_is_bounded_and_redacted(monkeypatch, error, attempts):
    post = Mock(side_effect=error)
    monkeypatch.setattr(llm_client.requests, "post", post)
    monkeypatch.setattr(llm_client, "sleep", Mock())
    with pytest.raises(llm_client.LLMError, match=type(error).__name__) as exc:
        llm_client._generate("Question", None, False, config.Settings())
    assert post.call_count == attempts and "private data" not in str(exc.value)


@pytest.mark.parametrize(("passes", "entailment", "status", "verdict"), [
    (True, .90, "partial", "SUPPORTED"),
    (True, .20, "partial", None),
    (False, .90, "failed", None),
])
def test_reranker_and_individual_passage_failures_preserve_scores(
    monkeypatch, passes, entailment, status, verdict
):
    rows = [passage(0), passage(1)]
    monkeypatch.setattr(pipeline, "search", lambda *args, **kwargs: [row.model_dump() for row in rows])
    monkeypatch.setattr(pipeline, "rerank", Mock(side_effect=RuntimeError("reranker failed")))

    def score(*args, evidence_id, **kwargs):
        if evidence_id == "chunk_1" or not passes:
            raise ValueError("passage failed")
        return nli.PairScores({}, {"entailment": entailment, "neutral": .95 - entailment, "contradiction": .05})

    monkeypatch.setattr(nli, "score_pair", score)
    result = pipeline.verify_one_claim("Claim", settings=config.Settings(), allow_partial=True)
    assert result.evidence == rows
    assert result.status == status and result.verdict == verdict
    assert list(result.nli_scores) == (["chunk_0"] if passes else [])
    assert "Used FAISS order" in result.processing_errors[0]


def test_empty_retrieval_is_nei_but_failed_retrieval_is_unverified(monkeypatch):
    search = Mock(side_effect=[[], OSError("index unavailable")])
    monkeypatch.setattr(pipeline, "search", search)
    settings = config.Settings()
    empty = pipeline.verify_one_claim("Claim", settings=settings, allow_partial=True)
    failed = pipeline.verify_one_claim("Claim", settings=settings, allow_partial=True)
    assert (empty.status, empty.verdict, empty.reason) == ("completed", "NEI", "No evidence was retrieved.")
    assert (failed.status, failed.verdict) == ("failed", None)


def test_research_retrieval_preserves_faiss_order_on_reranker_failure(monkeypatch):
    monkeypatch.setattr(graph, "search", lambda *args, **kwargs: [passage(0).model_dump()])
    monkeypatch.setattr(graph, "rerank", Mock(side_effect=RuntimeError("reranker failure")))
    update = graph._run_node(ReportState(question="Q"), name="retrieve", operation=graph._retrieve,
                             settings=config.Settings())
    assert update["evidence_chunks"] == [passage(0)]
    assert update["node_status"]["retrieve"] == "partial"


def test_citation_scoring_keeps_other_checks(monkeypatch):
    rows = [passage(0), passage(1)]
    monkeypatch.setattr(validator, "load_chunk_metadata", lambda path: [row.model_dump() for row in rows])
    monkeypatch.setattr(validator, "score_pair", Mock(side_effect=[
        RuntimeError("scoring failed"), nli.PairScores({}, {"entailment": .9}),
    ]))
    state = ReportState(question="Q", evidence_chunks=rows, draft=DraftState(answer="Claim [0] [1]", status="ok"))
    update = graph._run_node(state, name="citation", operation=graph._citation, settings=config.Settings())
    assert [item.status for item in update["citation_checks"]] == ["unverified", "supported"]
    assert update["node_status"]["citation"] == "partial"


def test_failed_claim_is_retained_next_to_successful_claim(monkeypatch):
    result = ClaimResult(claim_id="claim_2", claim_text="Second", evidence=[], verdict="NEI",
                         nli_scores={}, confidence=0, nli_model_name="model")
    monkeypatch.setattr(graph, "verify_one_claim", Mock(side_effect=[RuntimeError("failure"), result]))
    state = ReportState(question="Q", claims=["First", "Second"], node_status={"relevance_filter": "done"})
    update = graph._run_node(state, name="verifier", operation=graph._verifier, settings=config.Settings())
    assert [item.verdict for item in update["results"]] == [None, "NEI"]
    assert update["node_status"]["verifier"] == "partial"


def test_report_counts_partial_and_unverified_separately():
    result = ClaimResult(claim_id="claim_1", claim_text="Claim", evidence=[], verdict="SUPPORTED",
                         nli_scores={}, confidence=.9, nli_model_name="model", status="partial",
                         reason="Verdict is provisional because processing was incomplete.")
    unverified = result.model_copy(update={"claim_id": "claim_2", "verdict": None, "status": "failed"})
    report = render_report(ReportState(question="Q", results=[result, unverified]))
    assert "- SUPPORTED: 0" in report and "- Provisional: 1" in report and "- Unverified: 1" in report
    assert "Verdict is provisional" in report


def test_provider_outage_preserves_retrieval_and_skips_subsequent_provider_calls(monkeypatch):
    monkeypatch.setattr(graph, "load_benchmark_settings", config.Settings)
    monkeypatch.setattr(graph, "plan_research_question", Mock(side_effect=llm_client.LLMError("provider down")))
    monkeypatch.setattr(graph, "search", lambda *args, **kwargs: [passage(0).model_dump()])
    monkeypatch.setattr(graph, "rerank", lambda query, candidates, **kwargs: candidates)
    monkeypatch.setattr(graph, "extract_evidence_facets",
                        Mock(side_effect=llm_client.LLMError("provider down")))
    draft = Mock()
    monkeypatch.setattr(graph, "draft_answer", draft)
    state = graph.run("Does this work?")
    assert state.workflow_status == "partial" and state.evidence_chunks == [passage(0)]
    assert state.node_status["planner"] == "failed" and state.report_markdown
    assert state.node_status["claim_extractor"] == state.node_status["verifier"] == "skipped"
    assert "No draft answer was generated." in state.report_markdown
    draft.assert_not_called()


def test_direct_claim_runs_from_streamlit_without_hosted_key(monkeypatch):
    monkeypatch.setattr(data_loaders, "startup_checks",
                        lambda: data_loaders.Readiness("gemini", "Set GEMINI_API_KEY to use Gemini."))
    planner = Mock(side_effect=AssertionError("Unexpected hosted call"))
    monkeypatch.setattr(graph, "plan_research_question", planner)
    provider_request = Mock(side_effect=AssertionError("Unexpected provider request"))
    monkeypatch.setattr(llm_client, "_post", provider_request)
    graph_calls = []

    def run_without_graph(question, *, mode="research", on_progress=None):
        graph_calls.append((question, mode))
        return ReportState(
            question=question,
            mode=mode,
            results=[ClaimResult(
                claim_id="claim_1", claim_text=question, evidence=[], verdict="NEI",
                nli_scores={}, confidence=0, nli_model_name="test",
            )],
            node_status={"verifier": "done", "report": "skipped"},
        )

    monkeypatch.setattr(graph, "run", run_without_graph)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py")).run()
    assert next(button for button in app.button if button.label == "Run").disabled
    app.radio(key="verification_mode").set_value("claim").run()
    app.text_input(key="direct_claim").set_value("A factual claim.")
    next(button for button in app.button if button.label == "Run").click().run()
    state = app.session_state["report_state"]
    assert graph_calls == [("A factual claim.", "claim")]
    assert not app.exception and state.workflow_status == "completed"
    assert state.results[0].claim_text == "A factual claim."
    assert list(state.node_status.values()).count("done") == 1
    assert state.node_status["report"] == "skipped" and not state.report_markdown
    assert not app.get("download_button")
    planner.assert_not_called()
    provider_request.assert_not_called()
