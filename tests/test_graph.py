"""Exercise workflow nodes with model and network boundaries replaced by fakes."""

from pathlib import Path
from secrets import token_urlsafe

import numpy as np
import pytest

from src.agents import graph
from src.agents.claim_extractor import ExtractionResult, RejectedClaim
from src.agents.drafter import DraftResult
from src.agents.planner import (
    DeterministicFallbackPlan, ResearchPlanResponse, ResearchQuestionScopeError,
)
from src.agents.structured import LLMValidationError, ValidationDetail
from src.config import Settings
from src.evidence_eligibility import EvidenceCandidate
from src.llm_client import LLMError
from src.report import render_report
from src.schemas import (
    CitationCheck, ClaimEvidenceLink, ClaimResult, ClaimTrace, DraftSentence, DraftState, Evidence,
    EvidenceFacetObservation, FacetAssessment,
    EvidenceSourceIdentity, EvidenceSourceTrace, QuestionFacet, ReportState, ResearchQuestionSpec,
)

QUESTION = "Does the treatment reduce fractures?"
CLAIM = "The treatment reduces fractures."
OTHER = "The treatment improves mobility."
UNRELATED = "Solar panels produce electricity."
SUB_QUESTIONS = ["What treatment was studied?", "What outcomes were measured?", "How many fractures occurred?"]
EVIDENCE = Evidence(
    evidence_id="chunk_0", chunk_id=0, doc_id=12, sent_start=0,
    title="Trial", text="The treatment reduces fractures.", retrieval_score=0.8, rerank_score=0.9,
)


def typed_plan(question: str) -> ResearchPlanResponse:
    return ResearchPlanResponse(
        sub_questions=SUB_QUESTIONS,
        research_question_spec=ResearchQuestionSpec(
            original_question=question,
            population=QuestionFacet(requirement="required", original_wording="adults",
                                     normalized_value="adults"),
            intervention=QuestionFacet(requirement="required", original_wording="treatment",
                                       normalized_value="treatment"),
            comparator=QuestionFacet(requirement="required", original_wording="placebo",
                                     normalized_value="placebo"),
            outcome=QuestionFacet(requirement="required", original_wording="fractures",
                                  normalized_value="fractures"),
            study_design=QuestionFacet(requirement="required", original_wording="randomized trial",
                                       normalized_value="randomized trial"),
        ),
    )


def source_trace(evidence: Evidence, observations: dict[str, EvidenceFacetObservation], *,
                extraction_status: str = "completed", failure: str | None = None) -> EvidenceSourceTrace:
    identity = EvidenceSourceIdentity(
        source_key=f"passage:{evidence.doc_id}:{evidence.evidence_id}:{evidence.chunk_id}",
        identity_level="passage", document_ids=[evidence.doc_id],
        evidence_ids=[evidence.evidence_id], chunk_ids=[evidence.chunk_id],
    )
    return EvidenceSourceTrace(
        source_identity=identity, passage_text=evidence.text,
        extraction_status=extraction_status, extraction_failure=failure,
        observations=observations,
    )


def compatible_observations() -> dict[str, EvidenceFacetObservation]:
    return {
        "population": EvidenceFacetObservation(original_wording="adults", normalized_value="adults"),
        "intervention": EvidenceFacetObservation(original_wording="treatment", normalized_value="treatment"),
        "comparator": EvidenceFacetObservation(original_wording="placebo", normalized_value="placebo"),
        "outcome": EvidenceFacetObservation(original_wording="fractures", normalized_value="fractures"),
        "study_design": EvidenceFacetObservation(original_wording="randomized trial",
                                                 normalized_value="randomized trial"),
    }


def answerability_source(evidence: Evidence, spec: ResearchQuestionSpec, *,
                         status: str = "compatible", missing: str | None = None) -> EvidenceSourceTrace:
    base = source_trace(evidence, compatible_observations())
    assessments = []
    for name in ("population", "intervention", "comparator", "outcome", "study_design"):
        requested = getattr(spec, name)
        facet_status = ("missing" if name == missing else
                        "mismatch" if status == "incompatible" and name == "intervention" else "match")
        assessments.append(FacetAssessment(
            facet=name, requested=requested, status=facet_status,
            observed_original_wording=requested.original_wording if facet_status == "match" else None,
            observed_normalized_value=requested.normalized_value if facet_status == "match" else None,
            reason=("Required facet was not reported." if facet_status == "missing" else
                    "Explicit mismatch." if facet_status == "mismatch" else "Matched."),
        ))
    return EvidenceSourceTrace(
        source_identity=base.source_identity, passage_text=evidence.text,
        question_assessment_status="eligibility_assessed", extraction_status="completed",
        observations=base.observations, facet_assessments=assessments,
        eligibility_status=status,
        eligibility_reasons=["fixture eligibility decision"],
        passed_to_drafting=status == "compatible",
        draft_decision=("included_compatible" if status == "compatible" else
                        "excluded_incompatible" if status == "incompatible" else "excluded_unresolved"),
        draft_decision_reason="fixture decision",
    )


def answerability_claim(evidence: Evidence, source: EvidenceSourceTrace, claim_id: str = "c1",
                        verdict: str = "SUPPORTED") -> ClaimTrace:
    link = ClaimEvidenceLink(
        claim_id=claim_id, source_identity=source.source_identity,
        evidence_ids=[evidence.evidence_id], document_ids=[evidence.doc_id],
        chunk_ids=[evidence.chunk_id], evidence_text=evidence.text, verdict=verdict,
        nli_scores={
            "entailment": 0.9 if verdict == "SUPPORTED" else 0.05,
            "contradiction": 0.9 if verdict == "REFUTED" else 0.05,
            "neutral": 0.9 if verdict == "NEI" else 0.05,
        },
        eligibility_status=source.eligibility_status,
        eligibility_source="research_source_trace", verification_status="scored",
    )
    return ClaimTrace(
        claim_id=claim_id, original_position=1, claim_text=CLAIM,
        evaluation_status="completed", verification_status="completed", verdict=verdict,
        evidence=[evidence], nli_scores={evidence.evidence_id: link.nli_scores},
        nli_evidence_links=[link],
    )


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(relevance_min_sim=0.6)
    monkeypatch.setattr(graph, "load_benchmark_settings", lambda: settings)
    monkeypatch.setattr(graph, "plan_research_question", typed_plan)
    monkeypatch.setattr(graph, "search", lambda query, **kwargs: [EVIDENCE.model_dump()])
    monkeypatch.setattr(graph, "rerank", lambda query, candidates, **kwargs: candidates)
    monkeypatch.setattr(graph, "extract_evidence_facets", lambda passage, identity, **kwargs: EvidenceCandidate(
        source_identity=identity, document_id=identity.document_ids[0],
        evidence_id=identity.evidence_ids[0], chunk_id=identity.chunk_ids[0],
        passage_text=passage,
        observations={
            "population": EvidenceFacetObservation(original_wording="adults", normalized_value="adults"),
            "intervention": EvidenceFacetObservation(original_wording="treatment", normalized_value="treatment"),
            "comparator": EvidenceFacetObservation(original_wording="placebo", normalized_value="placebo"),
            "outcome": EvidenceFacetObservation(original_wording="fractures", normalized_value="fractures"),
            "study_design": EvidenceFacetObservation(original_wording="randomized trial",
                                                     normalized_value="randomized trial"),
        },
    ))
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: DraftResult(
        f"{CLAIM} [0]", "ok", sentences=[DraftSentence(sentence_id=1, text=CLAIM, chunk_ids=[0])]
    ))
    monkeypatch.setattr(graph, "extract_claims", lambda text="", **kwargs: ExtractionResult(
        [CLAIM, OTHER], "ok", [RejectedClaim(2, "It helps.", "pronoun")]
    ))
    monkeypatch.setattr(graph, "embed_texts", lambda texts, **kwargs: np.ones((len(texts), 1)))
    monkeypatch.setattr(graph, "verify_one_claim", lambda text, claim_id, **kwargs: ClaimResult(
        claim_id=claim_id, claim_text=text, evidence=[EVIDENCE], verdict="SUPPORTED",
        nli_scores={EVIDENCE.evidence_id: {"entailment": 0.9}}, confidence=0.9,
        nli_model_name="test fixture",
    ))
    monkeypatch.setattr(graph, "detect_conflicts", lambda results, **kwargs: [])
    monkeypatch.setattr(graph, "validate_draft", lambda answer, chunks, **kwargs: [
        CitationCheck(
            reference="0", exists=True, title_match_score=1.0, supports_claim=True, status="supported"
        )
    ])


def run_nodes() -> ReportState:
    """Exercise the node wrappers even when LangGraph isn't installed."""
    settings = graph.load_benchmark_settings()
    state = graph._initial_state(QUESTION, settings)
    for name, operation in graph.OPERATIONS.items():
        updates = graph._run_node(state, name=name, operation=operation, settings=settings)
        state = state.model_copy(update=updates)
    return state


@pytest.mark.usefixtures("fakes")
def test_happy_path_state_fields() -> None:
    state = run_nodes()
    assert state.question == QUESTION and state.sub_questions == SUB_QUESTIONS
    assert state.research_question_spec is not None
    assert state.research_question_spec.original_question == QUESTION
    assert state.research_question_spec_status == "available"
    assert state.planner_source == "llm"
    assert state.planner_fallback_reason is None
    assert state.evidence_chunks == [EVIDENCE]
    assert len(state.evidence_source_traces) == 1
    source_trace = state.evidence_source_traces[0]
    assert source_trace.source_identity.document_ids == [EVIDENCE.doc_id]
    assert source_trace.source_identity.evidence_ids == [EVIDENCE.evidence_id]
    assert source_trace.source_identity.chunk_ids == [EVIDENCE.chunk_id]
    assert source_trace.source_identity.study_id is None
    assert source_trace.extraction_status == "completed"
    assert source_trace.eligibility_status == "compatible"
    assert source_trace.question_assessment_status == "eligibility_assessed"
    assert source_trace.passed_to_drafting is True
    assert source_trace.draft_decision == "included_compatible"
    assert state.draft and state.draft.answer == f"{CLAIM} [0]"
    assert state.claims == [CLAIM, OTHER]
    assert state.rejected_claims == [{"index": 2, "preview": "It helps.", "reason": "pronoun"}]
    assert state.results[0].evidence == [EVIDENCE]
    assert state.results[0].nli_scores["chunk_0"]["entailment"] == 0.9
    assert state.citation_checks[0].status == "supported"
    assert [(trace.claim_id, trace.original_position, trace.claim_text)
            for trace in state.claim_traces] == [
                ("claim-0001", 1, CLAIM), ("claim-0002", 2, OTHER),
            ]
    assert all(trace.selection_status == "selected" and trace.relevance_score == 1.0
               for trace in state.claim_traces)
    assert all(trace.evaluation_status == "completed" and trace.verdict == "SUPPORTED"
               for trace in state.claim_traces)
    claim_link, = state.claim_traces[0].nli_evidence_links
    assert (claim_link.claim_id, claim_link.evidence_ids, claim_link.document_ids,
            claim_link.chunk_ids) == ("claim-0001", [EVIDENCE.evidence_id],
                                      [EVIDENCE.doc_id], [EVIDENCE.chunk_id])
    assert claim_link.evidence_text == EVIDENCE.text
    assert claim_link.nli_scores == {"entailment": 0.9}
    assert claim_link.eligibility_status == "compatible"
    assert claim_link.eligibility_source == "research_source_trace"
    assert claim_link.verification_status == "scored"
    assert claim_link.verdict_scope == "claim_aggregate"
    assert all(trace.evidence == [EVIDENCE] for trace in state.claim_traces)
    assert all(trace.final_verdict == "SUPPORTED" for trace in state.claim_traces)
    assert state.citation_status == "completed"
    assert state.question_answerability == "answer_provided"
    assert state.conflicts == [] and not state.errors
    assert state.report_markdown == render_report(state)
    assert set(state.node_status.values()) == {"done"}
    assert state.timings.keys() == state.node_status.keys()
    assert all(seconds >= 0 for seconds in state.timings.values())


@pytest.mark.usefixtures("fakes")
def test_planner_failure_is_redacted_and_raw_evidence_is_not_drafted(monkeypatch: pytest.MonkeyPatch) -> None:
    key = token_urlsafe()
    seen = []

    def fail(question: str) -> list[str]:
        raise RuntimeError(f"Planner failed with {key}")

    def search(query: str, **kwargs: object) -> list[dict[str, object]]:
        seen.append(query)
        return [EVIDENCE.model_dump()]

    monkeypatch.setattr(graph, "load_benchmark_settings", lambda: Settings(gemini_api_key=key))
    monkeypatch.setattr(graph, "plan_research_question", fail)
    monkeypatch.setattr(graph, "search", search)
    state = run_nodes()
    assert seen == [QUESTION]
    assert state.node_status["planner"] == "failed"
    assert state.planner_source == "failed"
    assert state.research_question_spec is None
    assert state.research_question_spec_status == "unavailable"
    assert state.node_status["report"] == "done"
    assert state.draft is None
    assert state.evidence_extraction_mode == "phase2_unavailable"
    assert state.evidence_source_traces[0].passed_to_drafting is False
    assert state.claim_extraction_evidence_chunks == []
    assert state.claim_extraction_status == "skipped_no_eligible_evidence"
    assert state.claims == [] and state.results == []
    error, = state.errors
    assert error.node == "planner" and error.error_type == "RuntimeError"
    assert error.message == "Planner failed with [REDACTED]"


def test_scope_planner_failure_blocks_drafting_and_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_plan(question: str) -> ResearchPlanResponse:
        raise ResearchQuestionScopeError(["sub_questions[0] adds unsupported population scope"])

    verification_calls = []
    monkeypatch.setattr(graph, "plan_research_question", fail_plan)
    monkeypatch.setattr(
        graph, "verify_one_claim",
        lambda *args, **kwargs: verification_calls.append(args),
    )
    settings = Settings()
    state = graph._initial_state(QUESTION, settings)
    planned = graph._run_node(
        state, name="planner", operation=graph.OPERATIONS["planner"], settings=settings,
    )
    failed_state = state.model_copy(update=planned | {"claims": [CLAIM]})

    assert failed_state.node_status["planner"] == "failed"
    assert failed_state.research_question_spec_status == "unavailable"
    assert graph._drafter(failed_state, settings) is None
    assert graph._verifier(failed_state, settings) is None
    assert verification_calls == []


def test_typed_planner_called_once_and_retrieval_inputs_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    search_calls = []
    rerank_calls = []

    def planner(question: str) -> ResearchPlanResponse:
        calls.append(question)
        return typed_plan(question)

    def search(query: str, *, k: int, settings: Settings) -> list[dict[str, object]]:
        search_calls.append((query, k))
        return [EVIDENCE.model_dump()]

    def rerank(query: str, candidates: list[dict[str, object]], *, top_n: int,
               settings: Settings) -> list[dict[str, object]]:
        rerank_calls.append((query, top_n))
        return candidates

    settings = Settings(retrieval_pool_size=100)
    monkeypatch.setattr(graph, "plan_research_question", planner)
    monkeypatch.setattr(graph, "search", search)
    monkeypatch.setattr(graph, "rerank", rerank)
    state = graph._initial_state(QUESTION, settings)
    plan_updates = graph._planner(state, settings)
    state = state.model_copy(update=plan_updates)
    retrieval_updates = graph._retrieve(state, settings)

    assert calls == [QUESTION]
    assert search_calls == [(question, 100) for question in SUB_QUESTIONS]
    assert rerank_calls == [(question, graph.EVIDENCE_LIMIT) for question in SUB_QUESTIONS]
    assert retrieval_updates["evidence_chunks"] == [EVIDENCE]


def test_deterministic_planner_fallback_continues_with_original_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = DeterministicFallbackPlan(
        sub_questions=[QUESTION],
        research_question_spec=ResearchQuestionSpec(original_question=QUESTION),
        planner_fallback_reason="ResearchQuestionScopeError",
    )
    seen = []
    monkeypatch.setattr(graph, "plan_research_question", lambda question: fallback)
    monkeypatch.setattr(
        graph, "search",
        lambda query, **kwargs: seen.append(query) or [EVIDENCE.model_dump()],
    )
    monkeypatch.setattr(graph, "rerank", lambda query, candidates, **kwargs: candidates)
    settings = Settings()
    state = graph._initial_state(QUESTION, settings)

    planned = graph._run_node(
        state, name="planner", operation=graph.OPERATIONS["planner"], settings=settings,
    )
    state = state.model_copy(update=planned)
    retrieval = graph._run_node(
        state, name="retrieve", operation=graph.OPERATIONS["retrieve"], settings=settings,
    )

    assert planned["node_status"]["planner"] == "done"
    assert planned["planner_source"] == "deterministic_fallback"
    assert planned["planner_fallback_reason"] == "ResearchQuestionScopeError"
    assert planned["sub_questions"] == [QUESTION]
    assert seen == [QUESTION]
    assert retrieval["evidence_chunks"] == [EVIDENCE]


def test_missing_typed_spec_marks_phase2_unavailable_and_keeps_safe_retrieval_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    monkeypatch.setattr(graph, "plan_research_question", lambda question: {"sub_questions": SUB_QUESTIONS})
    monkeypatch.setattr(graph, "search", lambda query, **kwargs: seen.append(query) or [EVIDENCE.model_dump()])
    monkeypatch.setattr(graph, "rerank", lambda query, candidates, **kwargs: candidates)
    state = graph._initial_state(QUESTION, Settings())
    planned = graph._run_node(state, name="planner", operation=graph.OPERATIONS["planner"],
                              settings=Settings())
    state = state.model_copy(update=planned)
    retrieved = graph._run_node(state, name="retrieve", operation=graph.OPERATIONS["retrieve"],
                                settings=Settings())
    assert planned["research_question_spec_status"] == "unavailable"
    assert planned["research_question_spec"] is None
    assert planned["sub_questions"] == []
    assert state.errors[0].node == "planner"
    assert seen == [QUESTION]
    assert retrieved["evidence_chunks"] == [EVIDENCE]


def test_typed_spec_with_wrong_original_question_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    malformed = ResearchPlanResponse(
        sub_questions=SUB_QUESTIONS,
        research_question_spec=ResearchQuestionSpec(original_question="Different question?"),
    )
    monkeypatch.setattr(graph, "plan_research_question", lambda question: malformed)
    state = graph._initial_state(QUESTION, Settings())
    update = graph._run_node(state, name="planner", operation=graph.OPERATIONS["planner"],
                             settings=Settings())
    assert update["research_question_spec"] is None
    assert update["research_question_spec_status"] == "unavailable"
    assert update["node_status"]["planner"] == "failed"
    assert "exactly match" in update["errors"][0].message


def test_claim_mode_skips_typed_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    def should_not_call(question: str) -> ResearchPlanResponse:
        raise AssertionError("claim mode invoked the research planner")

    monkeypatch.setattr(graph, "plan_research_question", should_not_call)
    state = graph._initial_state(QUESTION, Settings())
    state.mode = "claim"
    update = graph._run_node(state, name="planner", operation=graph.OPERATIONS["planner"],
                             settings=Settings())
    assert update["node_status"]["planner"] == "skipped"
    assert state.research_question_spec_status == "not_run"


def test_extraction_is_separate_from_eligibility_assessment():
    assert "evidence_facet_extraction" in graph.OPERATIONS
    assert "eligibility_assessment" in graph.OPERATIONS


def test_extraction_failure_is_isolated_per_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    first = EVIDENCE
    second = EVIDENCE.model_copy(update={
        "evidence_id": "chunk_1", "chunk_id": 1, "doc_id": 13, "text": "Second passage.",
    })
    calls = []

    def extract(passage: str, identity: EvidenceSourceIdentity, **kwargs) -> EvidenceCandidate:
        calls.append((passage, identity))
        if passage == first.text:
            raise ValueError("malformed extraction")
        return EvidenceCandidate(
            source_identity=identity, document_id=identity.document_ids[0],
            evidence_id=identity.evidence_ids[0], chunk_id=identity.chunk_ids[0],
            passage_text=passage,
            observations={"population": EvidenceFacetObservation(
                original_wording="Second", normalized_value="second", supporting_quote="Second",
                supporting_span_start=0, supporting_span_end=6,
            )},
        )

    monkeypatch.setattr(graph, "extract_evidence_facets", extract)
    state = ReportState(question=QUESTION, evidence_chunks=[first, second],
                        research_question_spec=ResearchQuestionSpec(original_question=QUESTION))
    update = graph._run_node(state, name="evidence_facet_extraction",
                             operation=graph.OPERATIONS["evidence_facet_extraction"], settings=Settings())
    traces = update["evidence_source_traces"]
    assert len(calls) == 2
    assert [(identity.document_ids, identity.evidence_ids, identity.chunk_ids, identity.study_id)
            for _, identity in calls] == [([12], ["chunk_0"], [0], None),
                                          ([13], ["chunk_1"], [1], None)]
    assert [trace.extraction_status for trace in traces] == ["failed", "completed"]
    assert traces[0].observations == {}
    assert traces[0].passage_text == first.text
    assert traces[0].eligibility_status == "not_assessed"
    assert traces[1].observations["population"].supporting_quote == "Second"
    assert traces[1].observations["population"].supporting_span_end == 6
    assert traces[1].passage_text == second.text
    assert len(update["errors"]) == 1
    assert update["node_status"]["evidence_facet_extraction"] == "partial"


def test_facet_validation_diagnostics_are_retained_with_passage_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = ValidationDetail(
        path=("facets", "population", "normalized_value"),
        message="Normalized values may only use terms supported by original wording.",
        error_type="value_error", context={}, attempt=1,
    )

    def fail_extraction(passage: str, identity: EvidenceSourceIdentity, **kwargs) -> EvidenceCandidate:
        raise LLMValidationError(
            "PassageFacetExtraction failed JSON or schema validation (value_error).",
            validation_details=(diagnostic,),
        )

    monkeypatch.setattr(graph, "extract_evidence_facets", fail_extraction)
    state = ReportState(
        question=QUESTION, evidence_chunks=[EVIDENCE],
        research_question_spec=ResearchQuestionSpec(original_question=QUESTION),
    )
    update = graph._extract_evidence_facets(state, Settings())
    trace = update["evidence_source_traces"][0]

    assert trace.extraction_status == "failed"
    assert trace.extraction_diagnostics_truncated == 0
    assert len(trace.extraction_diagnostics) == 1
    retained = trace.extraction_diagnostics[0]
    assert retained.evidence_id == "chunk_0"
    assert retained.chunk_id == 0
    assert retained.location == ["facets", "population", "normalized_value"]
    assert retained.error_type == "value_error"
    assert retained.message == diagnostic.message
    serialized = trace.model_dump(mode="json")
    assert serialized["extraction_diagnostics"][0]["chunk_id"] == 0


def test_invalid_passage_identity_is_traced_without_blocking_compatible_passage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid = EVIDENCE.model_copy(update={"evidence_id": "invalid-doc", "doc_id": -7})
    valid = EVIDENCE.model_copy(update={"evidence_id": "valid", "doc_id": 14, "chunk_id": 2})
    calls = []

    def extract(passage: str, identity: EvidenceSourceIdentity, **kwargs) -> EvidenceCandidate:
        calls.append(identity.evidence_ids[0])
        return EvidenceCandidate(
            source_identity=identity, document_id=identity.document_ids[0],
            evidence_id=identity.evidence_ids[0], chunk_id=identity.chunk_ids[0],
            passage_text=passage, observations=compatible_observations(),
        )

    monkeypatch.setattr(graph, "extract_evidence_facets", extract)
    spec = typed_plan(QUESTION).research_question_spec
    state = ReportState(question=QUESTION, research_question_spec=spec, evidence_chunks=[invalid, valid])
    extraction = graph._extract_evidence_facets(state, Settings())
    assert calls == ["valid"]
    assert extraction["evidence_extraction_status"] == "partial"
    assert extraction["evidence_extraction_mode"] == "phase2_spec"
    failed, completed = extraction["evidence_source_traces"]
    assert failed.source_identity is None
    assert (failed.document_id, failed.evidence_id, failed.chunk_id) == (-7, "invalid-doc", 0)
    assert failed.extraction_status == "failed"
    assert "non-negative" in failed.identity_failure
    assert failed.eligibility_status == "not_assessed"
    assert completed.extraction_status == "completed"

    assessed = graph._assess_evidence_eligibility(state.model_copy(update=extraction), Settings())
    failed, compatible = assessed["evidence_source_traces"]
    assert failed.eligibility_status == "not_assessed"
    assert failed.passed_to_drafting is False
    assert failed.draft_decision == "excluded_unresolved"
    assert compatible.eligibility_status == "compatible"
    assert assessed["claim_extraction_evidence_chunks"] == [valid]


def test_eligibility_policy_routes_only_compatible_assessed_evidence_to_drafter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compatible = EVIDENCE
    incompatible = EVIDENCE.model_copy(update={"evidence_id": "bad", "chunk_id": 1, "doc_id": 13})
    incomplete = EVIDENCE.model_copy(update={"evidence_id": "missing", "chunk_id": 2, "doc_id": 14})
    unknown = EVIDENCE.model_copy(update={"evidence_id": "unknown", "chunk_id": 3, "doc_id": 15})
    spec = typed_plan(QUESTION).research_question_spec
    incompatible_observations = compatible_observations()
    incompatible_observations["intervention"] = EvidenceFacetObservation(
        original_wording="vitamin D plus calcium", normalized_value="vitamin d plus calcium")
    incomplete_observations = compatible_observations()
    incomplete_observations["comparator"] = EvidenceFacetObservation(presence="absent")
    unknown_observations = compatible_observations()
    unknown_observations["outcome"] = EvidenceFacetObservation(presence="ambiguous")
    traces = [
        source_trace(compatible, compatible_observations()),
        source_trace(incompatible, incompatible_observations),
        source_trace(incomplete, incomplete_observations),
        source_trace(unknown, unknown_observations),
    ]
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_chunks=[compatible, incompatible, incomplete, unknown],
                        evidence_source_traces=traces)
    assessed = graph._assess_evidence_eligibility(state, Settings())
    state = state.model_copy(update=assessed)
    assert [trace.eligibility_status for trace in state.evidence_source_traces] == [
        "compatible", "incompatible", "incomplete", "unknown",
    ]
    assert [trace.draft_decision for trace in state.evidence_source_traces] == [
        "included_compatible", "excluded_incompatible", "excluded_unresolved", "excluded_unresolved",
    ]
    assert state.evidence_source_traces[1].facet_assessments[1].reason == "Explicit normalized facet values differ."
    assert "intervention (mismatch): Explicit normalized facet values differ." in (
        state.evidence_source_traces[1].draft_decision_reason
    )

    received = []
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: received.append(list(evidence))
                        or DraftResult(f"{CLAIM} [0]", "ok"))
    graph._drafter(state, Settings())
    assert received == [[compatible]]
    assert state.evidence_chunks == [compatible, incompatible, incomplete, unknown]
    assert state.claim_extraction_evidence_chunks == [compatible]

    extraction_inputs = []
    monkeypatch.setattr(graph, "extract_claims", lambda **kwargs: extraction_inputs.append(kwargs)
                        or ExtractionResult([CLAIM], "ok"))
    state.draft = DraftState(answer=None, status="insufficient_evidence")
    extraction = graph._claim_extractor(state, Settings())
    assert extraction_inputs == [{"evidence_chunks": [compatible]}]
    assert extraction["claims"] == [CLAIM]
    assert extraction["claim_extraction_status"] == "completed"


def test_missing_spec_and_extraction_failure_use_explicit_legacy_unassessed_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_spec_evidence = EVIDENCE
    failed_evidence = EVIDENCE.model_copy(update={"evidence_id": "failed", "chunk_id": 1})
    traces = [
        source_trace(missing_spec_evidence, compatible_observations()),
        source_trace(failed_evidence, {}, extraction_status="failed", failure="provider unavailable"),
    ]
    state = ReportState(question=QUESTION, evidence_chunks=[missing_spec_evidence, failed_evidence],
                        evidence_source_traces=traces)
    called = []
    monkeypatch.setattr(graph, "assess_evidence_eligibility",
                        lambda *args: called.append(args) or (_ for _ in ()).throw(AssertionError()))
    update = graph._assess_evidence_eligibility(state, Settings())
    assert called == []
    assert [item.eligibility_status for item in update["evidence_source_traces"]] == [
        "not_assessed", "not_assessed",
    ]
    assert [item.draft_decision for item in update["evidence_source_traces"]] == [
        "included_legacy_unassessed", "included_legacy_unassessed",
    ]
    assert update["evidence_source_traces"][0].question_assessment_status == "spec_unavailable"
    assert update["evidence_source_traces"][1].extraction_failure == "provider unavailable"
    assert update["claim_extraction_evidence_chunks"] == []


def test_one_eligibility_failure_does_not_invalidate_other_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    first = EVIDENCE
    second = EVIDENCE.model_copy(update={"evidence_id": "second", "chunk_id": 1, "doc_id": 13})
    traces = [source_trace(first, compatible_observations()),
              source_trace(second, compatible_observations())]
    state = ReportState(question=QUESTION, research_question_spec=typed_plan(QUESTION).research_question_spec,
                        evidence_chunks=[first, second], evidence_source_traces=traces)
    from src.evidence_eligibility import assess_evidence_eligibility

    real_assess = assess_evidence_eligibility
    calls = []

    def assess(spec: ResearchQuestionSpec, candidate: EvidenceCandidate):
        calls.append(candidate.evidence_id)
        if candidate.evidence_id == first.evidence_id:
            raise ValueError("bad candidate")
        return real_assess(spec, candidate)

    monkeypatch.setattr(graph, "assess_evidence_eligibility", assess)
    update = graph._run_node(state, name="eligibility_assessment",
                             operation=graph.OPERATIONS["eligibility_assessment"], settings=Settings())
    assert calls == [first.evidence_id, second.evidence_id]
    failed, successful = update["evidence_source_traces"]
    assert failed.eligibility_status == "not_assessed"
    assert failed.eligibility_failure is not None
    assert failed.draft_decision == "excluded_unresolved"
    assert successful.eligibility_status == "compatible"
    assert successful.passed_to_drafting is True
    assert update["claim_extraction_evidence_chunks"] == [second]
    assert update["node_status"]["eligibility_assessment"] == "partial"

    state = state.model_copy(update=update)
    claim_inputs = []
    monkeypatch.setattr(graph, "extract_claims", lambda **kwargs: claim_inputs.append(kwargs)
                        or ExtractionResult([CLAIM], "ok"))
    extraction = graph._claim_extractor(state, Settings())
    assert claim_inputs == [{"evidence_chunks": [second]}]
    assert extraction["claims"] == [CLAIM]
    received = []
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: received.append(list(evidence))
                        or DraftResult(f"{CLAIM} [1]", "ok"))
    graph._drafter(state, Settings())
    assert received == [[second]]


def test_empty_retrieval_and_missing_question_spec_are_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(graph, "extract_evidence_facets", lambda *args: calls.append(args))
    empty = ReportState(question=QUESTION)
    empty_update = graph._extract_evidence_facets(empty, Settings())
    assert empty_update["evidence_source_traces"] == []
    assert empty_update["evidence_extraction_status"] == "not_applicable"
    assert empty_update["evidence_extraction_mode"] == "legacy_no_spec"
    assert calls == []

    monkeypatch.setattr(graph, "extract_claims",
                        lambda **kwargs: (_ for _ in ()).throw(AssertionError("raw evidence fallback")))
    raw_only = ReportState(question=QUESTION, evidence_chunks=[EVIDENCE])
    skipped = graph._run_node(raw_only, name="claim_extractor",
                              operation=graph.OPERATIONS["claim_extractor"], settings=Settings())
    assert skipped["node_status"]["claim_extractor"] == "skipped"
    assert skipped["claims"] == []
    assert skipped["claim_extraction_status"] == "skipped_no_eligible_evidence"
    assert raw_only.claim_extraction_evidence_chunks == []

    legacy_draft = ReportState(
        question=QUESTION, evidence_chunks=[EVIDENCE],
        draft=DraftState(answer=CLAIM, status="ok"),
    )
    skipped_legacy = graph._run_node(legacy_draft, name="claim_extractor",
                                     operation=graph.OPERATIONS["claim_extractor"], settings=Settings())
    assert skipped_legacy["claims"] == []
    assert skipped_legacy["claim_extraction_status"] == "skipped_no_eligible_evidence"

    state = ReportState(question=QUESTION, evidence_chunks=[EVIDENCE])
    monkeypatch.setattr(graph, "extract_evidence_facets", lambda passage, identity, **kwargs: EvidenceCandidate(
        source_identity=identity, document_id=identity.document_ids[0],
        evidence_id=identity.evidence_ids[0], chunk_id=identity.chunk_ids[0],
    ))
    trace, = graph._extract_evidence_facets(state, Settings())["evidence_source_traces"]
    assert trace.extraction_status == "completed"
    assert trace.question_assessment_status == "spec_unavailable"
    assert trace.eligibility_status == "not_assessed"
    assert state.question_answerability_assessment is None

    empty_state = ReportState(question=QUESTION, research_question_spec=typed_plan(QUESTION).research_question_spec)
    empty_update = graph._assess_evidence_eligibility(empty_state, Settings())
    assert empty_update["evidence_source_traces"] == []
    assert empty_update["errors"] == []
    empty_extraction = graph._extract_evidence_facets(empty_state, Settings())
    assert empty_extraction["evidence_extraction_status"] == "no_usable_evidence"
    assert empty_extraction["evidence_extraction_mode"] == "phase2_spec"


def test_claim_mode_skips_passage_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph, "extract_evidence_facets",
                        lambda *args: (_ for _ in ()).throw(AssertionError("unexpected extraction")))
    state = graph._initial_state(QUESTION, Settings())
    state.mode = "claim"
    state.evidence_chunks = [EVIDENCE]
    update = graph._run_node(state, name="evidence_facet_extraction",
                             operation=graph.OPERATIONS["evidence_facet_extraction"], settings=Settings())
    assert update["node_status"]["evidence_facet_extraction"] == "skipped"


def test_claim_mode_skips_eligibility_assessment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph, "assess_evidence_eligibility",
                        lambda *args: (_ for _ in ()).throw(AssertionError("unexpected assessment")))
    state = graph._initial_state(QUESTION, Settings())
    state.mode = "claim"
    state.evidence_source_traces = [source_trace(EVIDENCE, compatible_observations())]
    update = graph._run_node(state, name="eligibility_assessment",
                             operation=graph.OPERATIONS["eligibility_assessment"], settings=Settings())
    assert update["node_status"]["eligibility_assessment"] == "skipped"


@pytest.mark.usefixtures("fakes")
def test_draft_receives_the_same_retrieved_evidence_after_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    received = []
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: received.append(list(evidence))
                        or DraftResult(f"{CLAIM} [0]", "ok"))
    run_nodes()
    assert received == [[EVIDENCE]]


@pytest.mark.usefixtures("fakes")
def test_passage_provider_failure_does_not_change_draft_input_or_skip_drafting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received = []
    monkeypatch.setattr(graph, "extract_evidence_facets",
                        lambda *args: (_ for _ in ()).throw(LLMError("extraction provider down")))
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: received.append(list(evidence))
                        or DraftResult(f"{CLAIM} [0]", "ok"))
    state = run_nodes()
    assert received == []
    assert state.evidence_source_traces[0].extraction_status == "failed"
    assert state.node_status["drafter"] == "skipped"
    assert state.node_status["claim_extractor"] == "skipped"
    assert state.claim_extraction_evidence_chunks == []
    assert state.claim_extraction_status == "skipped_no_eligible_evidence"
    assert state.claims == [] and state.results == []


@pytest.mark.usefixtures("fakes")
def test_incompatible_draft_exclusion_does_not_rewrite_independent_nli_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = compatible_observations()
    observations["intervention"] = EvidenceFacetObservation(
        original_wording="vitamin D plus calcium", normalized_value="vitamin d plus calcium")
    monkeypatch.setattr(graph, "extract_evidence_facets", lambda passage, identity, **kwargs: EvidenceCandidate(
        source_identity=identity, document_id=identity.document_ids[0],
        evidence_id=identity.evidence_ids[0], chunk_id=identity.chunk_ids[0],
        passage_text=passage, observations=observations,
    ))
    draft_calls = []
    monkeypatch.setattr(graph, "draft_answer", lambda *args: draft_calls.append(args))
    state = run_nodes()
    assert state.evidence_source_traces[0].eligibility_status == "incompatible"
    assert state.evidence_source_traces[0].passed_to_drafting is False
    assert draft_calls == []
    assert state.claim_extraction_evidence_chunks == []
    assert state.claims == [] and state.results == []
    assert state.claim_extraction_status == "skipped_no_eligible_evidence"


def test_claim_extractor_filters_draft_sentences_to_eligible_chunk_provenance(monkeypatch):
    eligible = EVIDENCE
    excluded = EVIDENCE.model_copy(update={"evidence_id": "excluded", "chunk_id": 7, "doc_id": 17})
    eligible_sentence = DraftSentence(sentence_id=1, text="Eligible sentence.", chunk_ids=[eligible.chunk_id])
    mixed_sentence = DraftSentence(sentence_id=2, text="Mixed source sentence.",
                                   chunk_ids=[eligible.chunk_id, excluded.chunk_id])
    excluded_sentence = DraftSentence(sentence_id=3, text="Excluded sentence.", chunk_ids=[excluded.chunk_id])
    state = ReportState(
        question=QUESTION,
        draft=DraftState(answer="Eligible sentence. Mixed source sentence. Excluded sentence.", status="ok",
                         sentences=[eligible_sentence, mixed_sentence, excluded_sentence]),
        claim_extraction_evidence_chunks=[eligible],
    )
    seen = []
    monkeypatch.setattr(graph, "extract_claims", lambda text, **kwargs: seen.append((text, kwargs))
                        or ExtractionResult([CLAIM], "ok"))
    update = graph._claim_extractor(state, Settings())
    assert seen == [(
        "Eligible sentence.", {"draft_sentences": [eligible_sentence]},
    )]
    assert update["claim_extraction_status"] == "completed"


def test_empty_eligible_draft_sentences_skip_extraction(monkeypatch):
    monkeypatch.setattr(graph, "extract_claims",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must skip")))
    state = ReportState(
        question=QUESTION,
        draft=DraftState(answer="Untraced legacy answer.", status="ok"),
        claim_extraction_evidence_chunks=[EVIDENCE],
    )
    update = graph._claim_extractor(state, Settings())
    assert update["claims"] == []
    assert update["claim_extraction_status"] == "skipped_no_eligible_draft_sentences"


def test_phase2_spec_never_uses_raw_retrieval_when_extraction_is_empty_or_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = typed_plan(QUESTION).research_question_spec
    received = []
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: received.append(list(evidence)))

    empty = ReportState(
        question=QUESTION, research_question_spec=spec, evidence_chunks=[EVIDENCE],
        evidence_extraction_status="no_usable_evidence",
    )
    assert graph._drafter(empty, Settings()) is None
    assert received == []

    failed = ReportState(question=QUESTION, research_question_spec=spec, evidence_chunks=[EVIDENCE])
    monkeypatch.setattr(graph, "extract_evidence_facets",
                        lambda *args: (_ for _ in ()).throw(ValueError("provider failed")))
    extracted = graph._extract_evidence_facets(failed, Settings())
    eligibility = graph._assess_evidence_eligibility(failed.model_copy(update=extracted), Settings())
    failed = failed.model_copy(update=eligibility)
    assert failed.evidence_source_traces[0].eligibility_status == "not_assessed"
    assert failed.evidence_source_traces[0].passed_to_drafting is False
    assert graph._drafter(failed, Settings()) is None
    assert received == []

    planner_failed = ReportState(
        question=QUESTION, research_question_spec=None, research_question_spec_status="unavailable",
        evidence_chunks=[EVIDENCE], evidence_extraction_mode="phase2_unavailable",
    )
    assert graph._drafter(planner_failed, Settings()) is None
    assert received == []


def test_genuine_legacy_state_without_question_spec_keeps_raw_draft_fallback(monkeypatch):
    received = []
    monkeypatch.setattr(graph, "draft_answer", lambda question, evidence: received.append(list(evidence))
                        or DraftResult(f"{CLAIM} [0]", "ok"))
    state = ReportState(question=QUESTION, evidence_chunks=[EVIDENCE])
    graph._drafter(state, Settings())
    assert received == [[EVIDENCE]]


def test_claim_mode_skips_claim_extraction_and_keeps_direct_verification_path(monkeypatch):
    monkeypatch.setattr(graph, "extract_claims",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must skip")))
    called = []
    monkeypatch.setattr(graph, "verify_one_claim", lambda claim, **kwargs: called.append(claim) or ClaimResult(
        claim_id=kwargs["claim_id"], claim_text=claim, evidence=[EVIDENCE], verdict="SUPPORTED",
        nli_scores={EVIDENCE.evidence_id: {"entailment": 0.9}}, confidence=0.9,
        nli_model_name="mock",
    ))
    state = graph._initial_state(QUESTION, Settings())
    state.mode = "claim"
    state.claims = [QUESTION]
    claim_update = graph._run_node(state, name="claim_extractor",
                                   operation=graph.OPERATIONS["claim_extractor"], settings=Settings())
    verify_update = graph._verifier(state, Settings())
    assert claim_update["node_status"]["claim_extractor"] == "skipped"
    assert called == [QUESTION]
    assert verify_update["results"][0].verdict == "SUPPORTED"


@pytest.mark.usefixtures("fakes")
def test_extraction_trace_round_trips_through_v2_serializer(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.report import serialize_trace_v2
    import json

    state = run_nodes()
    payload = json.loads(json.dumps(serialize_trace_v2(state)))
    restored = EvidenceSourceTrace.model_validate(payload["evidence_sources"][0])
    assert restored == state.evidence_source_traces[0]
    assert payload["evidence_extraction_status"] == "completed"
    assert payload["evidence_extraction_mode"] == "phase2_spec"
    assert payload["claim_extraction_status"] == "completed"
    assert payload["claim_extraction_evidence"] == [{
        "evidence_id": EVIDENCE.evidence_id,
        "document_id": EVIDENCE.doc_id,
        "chunk_id": EVIDENCE.chunk_id,
    }]


def test_v2_trace_serializes_identity_failure_and_raw_passage_ids():
    from src.report import serialize_trace_v2

    invalid = EVIDENCE.model_copy(update={"evidence_id": "invalid-doc", "doc_id": -4})
    state = ReportState(
        question=QUESTION, research_question_spec=typed_plan(QUESTION).research_question_spec,
        evidence_extraction_status="failed", evidence_extraction_mode="phase2_spec",
        evidence_source_traces=[EvidenceSourceTrace(
            source_identity=None, document_id=invalid.doc_id, evidence_id=invalid.evidence_id,
            chunk_id=invalid.chunk_id, identity_failure="Invalid document identity: IDs must be non-negative.",
            passage_text=invalid.text, extraction_status="failed",
            extraction_failure="Evidence invalid-doc: invalid document identity.",
            question_assessment_status="awaiting_eligibility", eligibility_status="not_assessed",
        )],
    )
    payload = serialize_trace_v2(state)
    source = payload["evidence_sources"][0]
    assert payload["schema_version"] == 2
    assert payload["evidence_extraction_status"] == "failed"
    assert payload["evidence_extraction_mode"] == "phase2_spec"
    assert source["source_identity"] is None
    assert (source["document_id"], source["evidence_id"], source["chunk_id"]) == (-4, "invalid-doc", 0)
    assert "non-negative" in source["identity_failure"]
    restored = EvidenceSourceTrace.model_validate(source)
    assert restored.extraction_status == "failed"
    assert restored.eligibility_status == "not_assessed"


@pytest.mark.usefixtures("fakes")
def test_insufficient_draft_skips_citation_and_extracts_from_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    def extract(*, evidence_chunks: list[Evidence]) -> ExtractionResult:
        assert evidence_chunks == [EVIDENCE]
        return ExtractionResult([CLAIM], "ok")

    monkeypatch.setattr(graph, "extract_claims", extract)
    monkeypatch.setattr(graph, "draft_answer", lambda *args: DraftResult(
        None, "insufficient_evidence", "Comparison outcome missing."
    ))
    state = run_nodes()
    assert state.draft and state.draft.status == "insufficient_evidence"
    assert state.report_markdown and "Insufficient evidence: Comparison outcome missing" in state.report_markdown
    assert state.node_status["citation"] == "skipped"
    assert state.citation_status == "skipped"
    assert state.citation_skip_reason == "draft_insufficient_evidence_has_no_answer"
    assert state.question_answerability == "insufficient_evidence"
    assert state.node_status["verifier"] == "done" and state.results
    assert not state.errors


@pytest.mark.usefixtures("fakes")
def test_relevance_keeps_threshold_and_cap_exclusions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph, "load_benchmark_settings", lambda: Settings(max_claims=1))
    monkeypatch.setattr(graph, "extract_claims", lambda text, **kwargs: ExtractionResult(
        [OTHER, UNRELATED, CLAIM], "ok"))
    monkeypatch.setattr(graph, "embed_texts", lambda texts, **kwargs: np.array(
        [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [1.0, 0.0]]
    ))
    state = run_nodes()
    assert state.claims == [CLAIM]
    assert state.off_topic_claims == [OTHER, UNRELATED]
    assert state.relevance_scores == {OTHER: 0.8, UNRELATED: 0.0}
    assert [result.claim_text for result in state.results] == [CLAIM]
    assert [(trace.claim_id, trace.original_position, trace.selection_status,
             trace.exclusion_reason, trace.relevance_score) for trace in state.claim_traces] == [
        ("claim-0001", 1, "excluded", "maximum_claim_limit:1", 0.8),
        ("claim-0002", 2, "excluded", "below_relevance_threshold:0.000000<0.600000", 0.0),
        ("claim-0003", 3, "selected", None, 1.0),
    ]
    assert state.results[0].claim_id == "claim-0003"
    assert state.claim_traces[2].evidence == [EVIDENCE]
    assert state.claim_traces[2].nli_scores[EVIDENCE.evidence_id]["entailment"] == 0.9


@pytest.mark.usefixtures("fakes")
def test_failed_draft_is_reported_as_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> DraftResult:
        raise LLMValidationError("DraftResponse failed JSON validation (json_invalid).")

    monkeypatch.setattr(graph, "draft_answer", fail)
    monkeypatch.setattr(graph, "extract_claims", lambda **kwargs: ExtractionResult([CLAIM], "ok"))
    state = run_nodes()
    assert state.draft and state.draft.status == "failed"
    assert state.node_status["drafter"] == "failed"
    assert state.node_status["citation"] == "skipped"
    assert state.citation_skip_reason == "draft_generation_failed"
    assert state.question_answerability == "draft_failed"
    assert state.errors[0].error_type == "LLMValidationError"
    assert state.report_markdown and "Draft generation failed: LLMValidationError" in state.report_markdown
    assert "Insufficient evidence:" not in state.report_markdown


def test_mermaid_file_contains_workflow(tmp_path: Path) -> None:
    path = graph.export_mermaid(tmp_path / "docs" / "workflow.mmd")
    assert path.read_text(encoding="utf-8").splitlines() == [
        "flowchart TD",
        "    start --> planner",
        "    planner --> retrieve",
        "    retrieve --> evidence_facet_extraction",
        "    evidence_facet_extraction --> eligibility_assessment",
        "    eligibility_assessment --> drafter",
        "    drafter --> claim_extractor",
        "    claim_extractor --> relevance_filter",
        "    relevance_filter --> verifier",
        "    verifier --> contradiction",
        "    contradiction --> question_answerability_assessment",
        "    question_answerability_assessment --> citation",
        "    citation --> report",
        "    report --> finish",
    ]


def test_report_trace_records_reviewable_final_verdict() -> None:
    result = ClaimResult(
        claim_id="claim-0001", claim_text=CLAIM, evidence=[EVIDENCE], verdict="SUPPORTED",
        nli_scores={EVIDENCE.evidence_id: {"entailment": 0.9}}, confidence=0.9,
        nli_model_name="fixture", unresolved_evidence=True,
    )
    state = ReportState(
        question=QUESTION, results=[result],
        claim_traces=[ClaimTrace(
            claim_id="claim-0001", original_position=1, claim_text=CLAIM,
            selection_status="selected", evaluation_status="completed", verdict="SUPPORTED",
        )],
        node_status={"citation": "skipped"},
    )
    update = graph._report(state, Settings(resolve_source_metadata=False))
    trace, = update["claim_traces"]
    assert trace.verdict == "SUPPORTED"
    assert trace.final_verdict == "Unresolved conflict"
    assert "final verdict: Unresolved conflict" in update["report_markdown"]


@pytest.mark.usefixtures("fakes")
def test_langgraph_integration_with_fake_services() -> None:
    pytest.importorskip("langgraph.graph")
    actual = graph.run(QUESTION)
    expected = run_nodes()
    excluded = {"timings", "report_markdown"}
    assert actual.model_dump(exclude=excluded) == expected.model_dump(exclude=excluded)
    assert actual.report_markdown == render_report(actual)
    assert actual.timings.keys() == expected.timings.keys()


def test_verifier_links_independent_passages_without_initial_eligibility(monkeypatch):
    second = EVIDENCE.model_copy(update={
        "evidence_id": "independent-2", "chunk_id": 22, "doc_id": 19,
        "text": "A separately retrieved passage.",
    })
    result = ClaimResult(
        claim_id="c1", claim_text=CLAIM, evidence=[EVIDENCE, second], verdict="SUPPORTED",
        nli_scores={"chunk_0": {"entailment": 0.91}, "independent-2": {"entailment": 0.82}},
        confidence=0.91, nli_model_name="mock", status="completed",
    )
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: result)
    source = source_trace(EVIDENCE, compatible_observations())
    source.eligibility_status = "compatible"
    source.eligibility_reasons = ["all required facets matched"]
    state = ReportState(
        question=QUESTION, claims=[CLAIM], claim_traces=[ClaimTrace(
            claim_id="c1", original_position=1, claim_text=CLAIM,
            selection_status="selected", evaluation_status="pending",
        )], evidence_source_traces=[source], node_status={"relevance_filter": "done"},
    )
    trace, = graph._verifier(state, Settings())["claim_traces"]
    first, independent = trace.nli_evidence_links
    assert first.evidence_text == EVIDENCE.text and first.nli_scores == {"entailment": 0.91}
    assert first.eligibility_status == "compatible"
    assert independent.document_ids == [19] and independent.chunk_ids == [22]
    assert independent.source_identity.document_ids == [19]
    assert independent.eligibility_status == "not_assessed"
    assert independent.eligibility_source == "not_assessed"
    assert trace.verdict == "SUPPORTED" and trace.final_verdict == "SUPPORTED"


def test_verifier_missing_identity_and_no_evidence_are_not_fabricated(monkeypatch):
    invalid_identity_evidence = EVIDENCE.model_copy(update={"evidence_id": "", "doc_id": -1})
    result = ClaimResult(
        claim_id="c1", claim_text=CLAIM, evidence=[invalid_identity_evidence], verdict="NEI",
        nli_scores={"": {"neutral": 0.7}}, confidence=0.7, nli_model_name="mock",
    )
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: result)
    state = ReportState(question=QUESTION, mode="claim", claims=[CLAIM])
    trace, = graph._verifier(state, Settings())["claim_traces"]
    link, = trace.nli_evidence_links
    assert link.source_identity is None
    assert link.evidence_ids == [] and link.document_ids == [-1]
    assert link.eligibility_status == "not_assessed"
    assert trace.verdict == "NEI" and trace.verification_status == "completed"

    no_evidence = ClaimResult(
        claim_id="c1", claim_text=CLAIM, evidence=[], verdict="NEI", nli_scores={},
        confidence=0, nli_model_name="mock", reason="No evidence was retrieved.",
    )
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: no_evidence)
    empty_trace, = graph._verifier(state, Settings())["claim_traces"]
    assert empty_trace.verification_status == "no_evidence"
    assert empty_trace.verdict == "NEI" and not empty_trace.nli_evidence_links

    retrieval_failed = no_evidence.model_copy(update={
        "status": "failed", "verdict": None, "reason": "Verification was incomplete.",
        "processing_errors": ["Retrieval failed (RuntimeError)."],
    })
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: retrieval_failed)
    failed_trace, = graph._verifier(state, Settings())["claim_traces"]
    assert failed_trace.verification_status == "failed"
    assert failed_trace.verdict is None and failed_trace.final_verdict == "Unverified"
    assert failed_trace.verification_failures == ["Retrieval failed (RuntimeError)."]


def test_verifier_exception_partial_failure_and_unevaluated_claim(monkeypatch):
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    state = ReportState(question=QUESTION, claims=[CLAIM], node_status={"relevance_filter": "done"})
    failed, = graph._verifier(state, Settings())["claim_traces"]
    assert failed.verification_status == "failed" and failed.verdict is None
    assert failed.final_verdict == "Unverified" and not failed.nli_evidence_links
    assert failed.verification_failures == ["Verification failed (RuntimeError)."]

    second = EVIDENCE.model_copy(update={"evidence_id": "bad", "chunk_id": 2})
    partial = ClaimResult(
        claim_id="c1", claim_text=CLAIM, evidence=[EVIDENCE, second], verdict="SUPPORTED",
        nli_scores={EVIDENCE.evidence_id: {"entailment": 0.8}}, confidence=0.8,
        nli_model_name="mock", status="partial", processing_errors=["Passage bad failed (RuntimeError)."],
    )
    monkeypatch.setattr(graph, "verify_one_claim", lambda *args, **kwargs: partial)
    original = ClaimTrace(claim_id="c1", original_position=1, claim_text=CLAIM,
                          selection_status="selected", evaluation_status="pending")
    untouched = ClaimTrace(claim_id="c2", original_position=2, claim_text=OTHER)
    state = ReportState(question=QUESTION, claims=[CLAIM], claim_traces=[original, untouched],
                        node_status={"relevance_filter": "done"})
    evaluated, unevaluated = graph._verifier(state, Settings())["claim_traces"]
    assert evaluated.verification_status == "partial"
    assert evaluated.verdict == "SUPPORTED" and evaluated.final_verdict == "Provisional"
    assert [link.verification_status for link in evaluated.nli_evidence_links] == ["scored", "failed"]
    assert evaluated.nli_evidence_links[1].failure == "Passage bad failed (RuntimeError)."
    assert unevaluated.verification_status == "not_evaluated" and not unevaluated.nli_evidence_links


def test_v2_serialization_round_trips_claim_evidence_links(fakes):
    import json
    from src.report import serialize_trace_v2

    state = run_nodes()
    payload = json.loads(json.dumps(serialize_trace_v2(state)))
    restored = ClaimTrace.model_validate(payload["claims"][0])
    assert restored.nli_evidence_links == state.claim_traces[0].nli_evidence_links
    assert payload["schema_version"] == 2
    assert payload["question_answerability"] == "answer_provided"
    assert payload["question_answerability_source"] == "draft status; not independently adjudicated"


def test_integrated_answerability_requires_one_complete_eligible_source_and_linked_support(fakes):
    spec = typed_plan(QUESTION).research_question_spec
    source = answerability_source(EVIDENCE, spec)
    trace = answerability_claim(EVIDENCE, source)
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_source_traces=[source], claim_traces=[trace])
    update = graph._assess_question_answerability(state, Settings())
    assessment = update["question_answerability_assessment"]
    assert update["question_answerability_assessment_status"] == "completed"
    assert assessment.status == "answerable"
    assert assessment.question_spec.original_question == QUESTION
    coverage, = assessment.source_coverage
    assert coverage.source_identity == source.source_identity
    assert coverage.required_facets_covered == ["population", "intervention", "comparator", "outcome", "study_design"]
    assert coverage.supporting_claim_ids == ["c1"]
    assert coverage.claim_evidence_ids == {"c1": [EVIDENCE.evidence_id]}
    assert coverage.reason


def test_incomplete_and_unrelated_sources_are_not_combined():
    spec = typed_plan(QUESTION).research_question_spec
    first_evidence = EVIDENCE
    second_evidence = EVIDENCE.model_copy(update={"evidence_id": "second", "doc_id": 13, "chunk_id": 2})
    first = answerability_source(first_evidence, spec, status="incomplete", missing="outcome")
    second = answerability_source(second_evidence, spec, status="incomplete", missing="comparator")
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_source_traces=[first, second],
                        claim_traces=[answerability_claim(first_evidence, first, "c1"),
                                       answerability_claim(second_evidence, second, "c2")])
    result = graph._assess_question_answerability(state, Settings())["question_answerability_assessment"]
    assert result.status == "incomplete"
    unresolved = {item.source_identity.source_key: item.required_facets_unresolved
                  for item in result.source_coverage}
    assert unresolved[first.source_identity.source_key] == ["outcome"]
    assert unresolved[second.source_identity.source_key] == ["comparator"]
    assert result.required_facets_covered == [] and result.supporting_source is None


def test_complete_source_and_supported_partial_source_do_not_create_answerable_result():
    spec = typed_plan(QUESTION).research_question_spec
    complete_evidence = EVIDENCE
    partial_evidence = EVIDENCE.model_copy(update={
        "evidence_id": "partial", "doc_id": 31, "chunk_id": 31,
    })
    complete = answerability_source(complete_evidence, spec)
    partial = answerability_source(partial_evidence, spec, status="incomplete", missing="outcome")
    state = ReportState(
        question=QUESTION,
        research_question_spec=spec,
        evidence_source_traces=[complete, partial],
        claim_traces=[answerability_claim(partial_evidence, partial, "partial-support")],
    )

    update = graph._assess_question_answerability(state, Settings())
    result = update["question_answerability_assessment"]

    assert update["question_answerability_assessment_status"] == "completed"
    assert result.status == "unknown"
    assert "no single complete source" in result.reason
    coverage = {item.source_identity.source_key: item for item in result.source_coverage}
    assert coverage[complete.source_identity.source_key].required_facets_covered == [
        "population", "intervention", "comparator", "outcome", "study_design",
    ]
    assert coverage[complete.source_identity.source_key].supporting_claim_ids == []
    assert coverage[partial.source_identity.source_key].required_facets_unresolved == ["outcome"]
    assert coverage[partial.source_identity.source_key].supporting_claim_ids == ["partial-support"]


def test_support_from_another_source_legacy_or_independent_link_does_not_qualify():
    spec = typed_plan(QUESTION).research_question_spec
    eligible = answerability_source(EVIDENCE, spec)
    other_evidence = EVIDENCE.model_copy(update={"evidence_id": "other", "doc_id": 33, "chunk_id": 3})
    other = answerability_source(other_evidence, spec, status="incompatible")
    wrong_source_claim = answerability_claim(other_evidence, other, "c1")
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_source_traces=[eligible, other], claim_traces=[wrong_source_claim])
    result = graph._assess_question_answerability(state, Settings())["question_answerability_assessment"]
    assert result.status == "unknown"  # compatible coverage has no source-linked support
    assert result.source_coverage[0].supporting_claim_ids == []

    legacy = eligible.model_copy(update={
        "question_assessment_status": "spec_unavailable", "eligibility_status": "not_assessed",
        "eligibility_reasons": [], "facet_assessments": [], "passed_to_drafting": True,
        "draft_decision": "included_legacy_unassessed",
        "draft_decision_reason": "Included under legacy behavior.",
    })
    legacy_claim = answerability_claim(EVIDENCE, legacy)
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_source_traces=[legacy], claim_traces=[legacy_claim])
    result = graph._assess_question_answerability(state, Settings())["question_answerability_assessment"]
    assert result.status == "unknown" and result.source_coverage[0].eligibility_status == "not_assessed"

    independent_link = answerability_claim(other_evidence, other, "independent").nli_evidence_links[0].model_copy(update={
        "eligibility_status": "not_assessed", "eligibility_source": "not_assessed",
    })
    independent_trace = answerability_claim(other_evidence, other, "independent").model_copy(
        update={"nli_evidence_links": [independent_link]})
    compatible_state = ReportState(question=QUESTION, research_question_spec=spec,
                                   evidence_source_traces=[eligible], claim_traces=[independent_trace])
    result = graph._assess_question_answerability(compatible_state, Settings())["question_answerability_assessment"]
    assert result.status == "unknown" and not result.supporting_claim_ids


def test_missing_spec_extraction_or_eligibility_failures_and_empty_inputs_are_explicit():
    spec = typed_plan(QUESTION).research_question_spec
    absent = graph._assess_question_answerability(ReportState(question=QUESTION), Settings())
    assert absent["question_answerability_assessment"] is None
    assert absent["question_answerability_assessment_status"] == "not_assessed"

    empty = graph._assess_question_answerability(
        ReportState(question=QUESTION, research_question_spec=spec), Settings())
    assert empty["question_answerability_assessment"].status == "insufficient_evidence"

    failed_source = EvidenceSourceTrace(
        source_identity=source_trace(EVIDENCE, {}).source_identity, passage_text=EVIDENCE.text,
        extraction_status="failed", extraction_failure="extractor failed",
        question_assessment_status="extraction_unavailable",
    )
    failure_state = ReportState(question=QUESTION, research_question_spec=spec,
                                evidence_source_traces=[failed_source])
    result = graph._assess_question_answerability(failure_state, Settings())["question_answerability_assessment"]
    assert result.status == "unknown"
    assert result.source_coverage[0].eligibility_status == "not_assessed"
    assert "extractor failed" in result.source_coverage[0].reason

    failed_eligibility = failed_source.model_copy(update={
        "extraction_status": "completed", "extraction_failure": None,
        "question_assessment_status": "eligibility_failed", "eligibility_failure": "assessor failed",
    })
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_source_traces=[failed_eligibility])
    result = graph._assess_question_answerability(state, Settings())["question_answerability_assessment"]
    assert result.status == "unknown" and "assessor failed" in result.source_coverage[0].reason


def test_no_evaluated_claim_and_conflicting_sources_preserve_all_source_results():
    spec = typed_plan(QUESTION).research_question_spec
    first_source = answerability_source(EVIDENCE, spec)
    second_evidence = EVIDENCE.model_copy(update={"evidence_id": "ev2", "doc_id": 22, "chunk_id": 2})
    second_source = answerability_source(second_evidence, spec)
    no_claim_state = ReportState(question=QUESTION, research_question_spec=spec,
                                 evidence_source_traces=[first_source])
    no_claim = graph._assess_question_answerability(no_claim_state, Settings())["question_answerability_assessment"]
    assert no_claim.status == "unknown" and no_claim.source_coverage[0].supporting_claim_ids == []

    first_claim = answerability_claim(EVIDENCE, first_source, verdict="SUPPORTED")
    second_claim = answerability_claim(second_evidence, second_source, verdict="REFUTED")
    first_claim.claim_id = "same-claim"
    first_claim.nli_evidence_links[0].claim_id = "same-claim"
    second_claim.claim_id = "same-claim"
    second_claim.nli_evidence_links[0].claim_id = "same-claim"
    conflict_state = ReportState(question=QUESTION, research_question_spec=spec,
                                 evidence_source_traces=[first_source, second_source],
                                 claim_traces=[first_claim, second_claim])
    conflict = graph._assess_question_answerability(conflict_state, Settings())["question_answerability_assessment"]
    assert conflict.status == "conflicting_evidence"
    assert len(conflict.conflicts) == 1
    assert {item.source_key for item in conflict.conflicts[0].source_identities} == {
        first_source.source_identity.source_key, second_source.source_identity.source_key,
    }


def test_answerability_has_no_first_source_tie_break_and_ignores_draft_wording():
    from src.schemas import DraftState

    spec = typed_plan(QUESTION).research_question_spec
    first = answerability_source(EVIDENCE, spec)
    second_evidence = EVIDENCE.model_copy(update={"evidence_id": "second", "doc_id": 42, "chunk_id": 42})
    second = answerability_source(second_evidence, spec)
    traces = [answerability_claim(EVIDENCE, first, "c1"),
              answerability_claim(second_evidence, second, "c2")]
    assessment = graph._assess_question_answerability(ReportState(
        question=QUESTION, research_question_spec=spec, evidence_source_traces=[first, second],
        claim_traces=traces, draft=DraftState(answer="No answer", status="insufficient_evidence"),
    ), Settings())["question_answerability_assessment"]
    reversed_assessment = graph._assess_question_answerability(ReportState(
        question=QUESTION, research_question_spec=spec, evidence_source_traces=[second, first],
        claim_traces=list(reversed(traces)), draft=DraftState(answer="Answer provided", status="ok"),
    ), Settings())["question_answerability_assessment"]
    assert assessment.status == reversed_assessment.status == "answerable"
    assert assessment.supporting_source is reversed_assessment.supporting_source is None
    assert set(assessment.supporting_claim_ids) == set(reversed_assessment.supporting_claim_ids) == {"c1", "c2"}


def test_claim_wide_supported_verdict_cannot_make_an_unscored_source_sufficient():
    spec = typed_plan(QUESTION).research_question_spec
    source = answerability_source(EVIDENCE, spec)
    trace = answerability_claim(EVIDENCE, source, verdict="SUPPORTED")
    neutral_link = trace.nli_evidence_links[0].model_copy(update={
        "nli_scores": {"entailment": 0.005, "contradiction": 0.005, "neutral": 0.99},
    })
    trace = trace.model_copy(update={
        "nli_evidence_links": [neutral_link],
        "nli_scores": {EVIDENCE.evidence_id: {
            "entailment": 0.005, "contradiction": 0.005, "neutral": 0.99,
        }},
    })
    result = graph._assess_question_answerability(ReportState(
        question=QUESTION, research_question_spec=spec,
        evidence_source_traces=[source], claim_traces=[trace],
    ), Settings())["question_answerability_assessment"]
    assert trace.verdict == "SUPPORTED"  # Original claim-level verdict remains unchanged.
    assert result.status == "unknown"
    assert result.supporting_claim_ids == []


def test_answerability_failure_claim_mode_skip_nli_preservation_and_serialization(monkeypatch):
    import json
    from src.report import serialize_trace_v2

    spec = typed_plan(QUESTION).research_question_spec
    source = answerability_source(EVIDENCE, spec)
    trace = answerability_claim(EVIDENCE, source)
    before = trace.verdict
    state = ReportState(question=QUESTION, research_question_spec=spec,
                        evidence_source_traces=[source], claim_traces=[trace],
                        question_answerability="insufficient_evidence")
    monkeypatch.setattr(graph, "assess_question_answerability",
                        lambda *args: (_ for _ in ()).throw(RuntimeError("assessment unavailable")))
    update = graph._run_node(state, name="question_answerability_assessment",
                             operation=graph.OPERATIONS["question_answerability_assessment"], settings=Settings())
    assert update["question_answerability_assessment_status"] == "failed"
    assert "RuntimeError" in update["question_answerability_assessment_failure"]
    assert state.claim_traces[0].verdict == before
    assert state.question_answerability == "insufficient_evidence"
    failed_payload = serialize_trace_v2(state.model_copy(update=update))
    assert failed_payload["question_answerability_assessment_status"] == "failed"
    assert "assessment unavailable" in failed_payload["question_answerability_assessment_failure"]

    claim_mode = graph._run_node(state.model_copy(update={"mode": "claim"}),
                                 name="question_answerability_assessment",
                                 operation=graph.OPERATIONS["question_answerability_assessment"],
                                 settings=Settings())
    assert claim_mode["node_status"]["question_answerability_assessment"] == "skipped"

    monkeypatch.undo()
    result = graph._assess_question_answerability(state, Settings())
    serial_state = state.model_copy(update=result)
    payload = json.loads(json.dumps(serialize_trace_v2(serial_state)))
    assert payload["schema_version"] == 2
    assert payload["question_answerability"] == "insufficient_evidence"
    assert payload["question_answerability_assessment_status"] == "completed"
    assert payload["question_answerability_assessment"]["source_coverage"][0]["claim_evidence_ids"] == {
        "c1": [EVIDENCE.evidence_id],
    }
    assert ClaimTrace.model_validate(payload["claims"][0]).verdict == before
