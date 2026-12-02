"""Exercise report generation from local, synthetic workflow state."""

import json
from html import unescape
from pathlib import Path

import pytest

from src.report import render_report, save_report
from src.report import markdown
from src.schemas import (
    AnswerabilityConflict, CitationCheck, ClaimEvidenceLink, ClaimResult, ClaimTrace, Conflict,
    ConflictAnalysis, DraftState, Evidence, EvidenceEligibilityAssessment, EvidenceSourceIdentity, FacetAssessment,
    QuestionAnswerabilityAssessment, QuestionFacet, ReportState, ResearchQuestionSpec, SourceFacetCoverage,
)
from src.report import serialize_trace_v2, serialize_trace_v3


@pytest.fixture
def state() -> ReportState:
    left = Evidence(
        evidence_id="left", chunk_id=3, doc_id=12, sent_start=2, title="Trial A",
        text="Left | evidence\n**emphasis**", retrieval_score=0.8,
    )
    right = left.model_copy(update={
        "evidence_id": "right", "doc_id": 42, "title": "Trial B", "text": "Right evidence.",
    })
    return ReportState(
        question="Does the treatment help?",
        sub_questions=["What was measured?"],
        draft=DraftState(status="ok", answer="The treatment helps [3]."),
        evidence_chunks=[left],
        results=[
            ClaimResult(
                claim_id=claim_id, claim_text=claim, evidence=[evidence], verdict=verdict,
                nli_scores={}, confidence=0.9, nli_model_name="fixture",
            )
            for claim_id, claim, evidence, verdict in [
                ("a", "The treatment helps.", left, "SUPPORTED"),
                ("b", "The treatment causes harm.", right, "REFUTED"),
            ]
        ],
        conflicts=[Conflict(
            claim_id_a="a", claim_id_b="b", evidence_ids=["left", "right"], explanation="Fixture",
            scores={"topic_similarity": 0.8, "a_to_b": 0.9, "b_to_a": 0.7},
        )],
        citation_checks=[CitationCheck(
            reference=left.text, exists=True, title_match_score=0.8, supports_claim=False,
            status="citation_mismatch", entailment_score=0.2,
        )],
    )


def _answerable_assessment(question: str) -> QuestionAnswerabilityAssessment:
    facets = ("population", "intervention", "comparator", "outcome", "study_design")
    spec = ResearchQuestionSpec(
        original_question=question,
        **{name: QuestionFacet(requirement="required", original_wording=name, normalized_value=name)
           for name in facets},
    )
    identity = EvidenceSourceIdentity(
        source_key="passage:12:ev1:3", identity_level="passage",
        document_ids=[12], evidence_ids=["ev1"], chunk_ids=[3],
    )
    facet_assessments = [FacetAssessment(
        facet=name, requested=getattr(spec, name), status="match", observed_original_wording=name,
        observed_normalized_value=name,
    ) for name in facets]
    evidence_assessment = EvidenceEligibilityAssessment(
        status="compatible", question_spec=spec, source_identity=identity,
        facet_assessments=facet_assessments, reason="All required facets matched.",
    )
    coverage = SourceFacetCoverage(
        source_identity=identity, eligibility_status="compatible",
        required_facets_covered=list(facets), supporting_claim_ids=["claim-7"],
        claim_verdicts={"claim-7": "SUPPORTED"}, claim_evidence_ids={"claim-7": ["ev1"]},
        reason="This source covers all required facets and has linked support.",
    )
    return QuestionAnswerabilityAssessment(
        status="answerable", question_spec=spec, evidence_assessments=[evidence_assessment],
        supporting_source=identity, supporting_claim_ids=["claim-7"],
        required_facets_covered=list(facets), source_coverage=[coverage],
        reason="At least one source independently covers all required facets and has support.",
    )


def _incomplete_multi_source_assessment(question: str) -> QuestionAnswerabilityAssessment:
    facets = ("population", "intervention", "comparator", "outcome", "study_design")
    spec = ResearchQuestionSpec(
        original_question=question,
        **{name: QuestionFacet(requirement="required", original_wording=name, normalized_value=name)
           for name in facets},
    )
    identities = [EvidenceSourceIdentity(
        source_key=f"passage:{doc}:ev{doc}:{doc}", identity_level="passage",
        document_ids=[doc], evidence_ids=[f"ev{doc}"], chunk_ids=[doc],
    ) for doc in (21, 22)]
    first, second = identities
    evidence_assessments = [EvidenceEligibilityAssessment(
        status="incomplete", question_spec=spec, source_identity=identity,
        facet_assessments=[FacetAssessment(
            facet=missing_facet, requested=getattr(spec, missing_facet), status="missing",
            reason=f"{missing_facet} was not reported in this source.",
        )], reason=f"Source {identity.source_key} lacks {missing_facet}.",
    ) for identity, missing_facet in zip(identities, ("outcome", "population"), strict=True)]
    source_coverage = [
        SourceFacetCoverage(
            source_identity=first, eligibility_status="incomplete",
            required_facets_covered=["population"], required_facets_unresolved=["outcome"],
            supporting_claim_ids=["c21"], claim_verdicts={"c21": "SUPPORTED"},
            claim_evidence_ids={"c21": ["ev21"]}, reason="Outcome missing for source 21.",
        ),
        SourceFacetCoverage(
            source_identity=second, eligibility_status="incomplete",
            required_facets_covered=["outcome"], required_facets_unresolved=["population"],
            supporting_claim_ids=["c22"], claim_verdicts={"c22": "REFUTED"},
            claim_evidence_ids={"c22": ["ev22"]}, reason="Population missing for source 22.",
        ),
    ]
    return QuestionAnswerabilityAssessment(
        status="incomplete", question_spec=spec,
        evidence_assessments=evidence_assessments, source_coverage=source_coverage,
        reason="No single source covers all required facets.",
    )


def _conflicting_assessment(question: str) -> QuestionAnswerabilityAssessment:
    base = _answerable_assessment(question)
    first = base.source_coverage[0]
    second_identity = EvidenceSourceIdentity(
        source_key="passage:42:ev42:42", identity_level="passage",
        document_ids=[42], evidence_ids=["ev42"], chunk_ids=[42],
    )
    second_evidence = base.evidence_assessments[0].model_copy(update={"source_identity": second_identity})
    second_coverage = SourceFacetCoverage(
        source_identity=second_identity, eligibility_status="compatible",
        required_facets_covered=list(first.required_facets_covered), supporting_claim_ids=["claim-8"],
        claim_verdicts={"claim-8": "REFUTED"}, claim_evidence_ids={"claim-8": ["ev42"]},
        reason="This separate eligible source has refuting linked support.",
    )
    return QuestionAnswerabilityAssessment(
        status="conflicting_evidence", question_spec=base.question_spec,
        evidence_assessments=[base.evidence_assessments[0], second_evidence],
        source_coverage=[first, second_coverage],
        conflicts=[AnswerabilityConflict(
            kind="opposing_nli_verdicts", source_identities=[first.source_identity, second_identity],
            claim_id="same-claim", description="Compatible sources have opposing linked NLI verdicts.",
        )], reason="Conflicting evidence remains unresolved.",
    )


def test_report_has_all_sections(state: ReportState) -> None:
    report = render_report(state)
    assert report.startswith("# Fact Verification Report\n")
    assert "**Question:**" in report and "**Date (UTC):**" in report
    for heading in (
        "Sub-questions", "Executive summary", "Draft answer",
        "Independent Research Question Answerability (Phase 2)", "Claim-level NLI support (SUPPORTED)",
        "Refuted claims (REFUTED)", "Not enough info (NEI)", "Potential conflicts",
        "Citation checks", "Off-topic claims", "Rejected claims", "Research claim trace", "Pipeline run info",
        "Limitations", "References",
    ):
        assert f"\n## {heading}\n" in report
    assert "- SUPPORTED: 1" in report and "- REFUTED: 1" in report
    assert "- Citation issues: 1" in report
    assert "A: doc_id: 12" in report and "B: doc_id: 42" in report
    assert "min_direction_score: 0.700" in report
    assert "chunk_id: 3 · sent_start: 2" in report
    assert report.count("- doc_id: 12 · Trial A") == 1


def test_insufficient_evidence(state: ReportState) -> None:
    state.draft = DraftState(status="insufficient_evidence", reason="Outcome missing.")
    report = unescape(render_report(state))
    assert "- Draft status: insufficient_evidence" in report
    assert "Insufficient evidence: Outcome missing." in report


def test_empty_conflicts_and_nei() -> None:
    report = render_report(ReportState(question="Question"))
    assert "## Not enough info (NEI)\n\nNone\n" in report
    assert "## Potential conflicts\n\n*automated, needs human review*\n\nNone\n" in report


def test_markdown_displays_independent_answerability_and_source_linkage(state: ReportState) -> None:
    state.question_answerability = "insufficient_evidence"
    state.question_answerability_assessment = _answerable_assessment(state.question)
    state.question_answerability_assessment_status = "completed"
    report = unescape(render_report(state))
    section = report.split("## Independent Research Question Answerability (Phase 2)", 1)[1].split("\n## ", 1)[0]
    assert "Assessment execution status: completed" in section
    assert "Independent answerability status: answerable" in section
    assert "Legacy Draft-Derived Assessment: insufficient_evidence" in section
    assert "one eligible source to cover every required question facet" in section
    assert "passage:12:ev1:3" in section
    assert "Eligibility status: compatible" in section
    assert "Required facets covered: population, intervention, comparator, outcome, study_design" in section
    assert "Linked claim claim-7: verdict SUPPORTED · evidence IDs ev1" in section


def test_markdown_keeps_multi_source_coverage_and_unresolved_reasons_separate(state: ReportState) -> None:
    state.question_answerability_assessment = _incomplete_multi_source_assessment(state.question)
    state.question_answerability_assessment_status = "completed"
    report = unescape(render_report(state))
    section = report.split("## Independent Research Question Answerability (Phase 2)", 1)[1].split("\n## ", 1)[0]
    assert "Independent answerability status: incomplete" in section
    assert "passage:21:ev21:21" in section and "passage:22:ev22:22" in section
    assert "Required facets unresolved/not covered: outcome" in section
    assert "Required facets unresolved/not covered: population" in section
    assert "Linked claim c21: verdict SUPPORTED · evidence IDs ev21" in section
    assert "Linked claim c22: verdict REFUTED · evidence IDs ev22" in section
    assert "Source rationale/unresolved reason: Outcome missing for source 21." in section


def test_markdown_displays_unresolved_answerability_conflicts(state: ReportState) -> None:
    state.question_answerability_assessment = _conflicting_assessment(state.question)
    state.question_answerability_assessment_status = "completed"
    report = unescape(render_report(state))
    section = report.split("## Independent Research Question Answerability (Phase 2)", 1)[1].split("\n## ", 1)[0]
    assert "Independent answerability status: conflicting_evidence" in section
    assert "Unresolved conflicts" in section
    assert "opposing_nli_verdicts" in section and "same-claim" in section


def test_legacy_answerability_is_never_used_as_missing_phase2_result(state: ReportState) -> None:
    state.question_answerability = "answer_provided"
    report = unescape(render_report(state))
    section = report.split("## Independent Research Question Answerability (Phase 2)", 1)[1].split("\n## ", 1)[0]
    assert "Independent answerability status: not_assessed" in section
    assert "Independent assessment is unavailable" in section
    assert "Legacy Draft-Derived Assessment: answer_provided" in section
    assert "Independent answerability status: answer_provided" not in section


def test_pipe_and_newline_are_safe(state: ReportState) -> None:
    report = render_report(state)
    table = report.split("## Citation checks\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(table) == 3
    assert all(row.count("|") == 5 for row in table)
    assert "Left &#124; evidence &#42;&#42;emphasis&#42;&#42;" in table[2]
    assert "**citation&#95;mismatch**" in table[2]
    assert "Top retrieved evidence: Left &#124; evidence &#42;&#42;emphasis&#42;&#42;" in report


def test_report_shows_draft_warning_and_separate_evidence(state: ReportState) -> None:
    claim = state.results[0]
    decisive = state.results[1].evidence[0]
    claim.evidence.append(decisive)
    claim.nli_scores = {"left": {"entailment": 0.6}, "right": {"entailment": 0.9}}
    report = unescape(render_report(state))
    draft = report.split("## Draft answer", 1)[1].split("## Claim-level NLI support", 1)[0]
    assert "Draft status: generation ok" in draft
    assert "refuted claims, citation issues" in draft
    assert "Top retrieved evidence: Left" in report
    assert "Decisive NLI evidence: Right evidence." in report
    assert "Max pair score: 0.900" in report


def test_markdown_distinguishes_claim_nli_from_question_eligibility(state: ReportState) -> None:
    evidence = state.results[0].evidence[0]
    compatible = ClaimEvidenceLink(
        claim_id="a", evidence_ids=["left"], document_ids=[12], chunk_ids=[3],
        source_identity=EvidenceSourceIdentity(
            source_key="passage:12:left:3", identity_level="passage",
            document_ids=[12], evidence_ids=["left"], chunk_ids=[3],
        ),
        evidence_text=evidence.text, verdict="SUPPORTED", nli_scores={"entailment": 0.91},
        eligibility_status="compatible", eligibility_source="research_source_trace",
        verification_status="scored",
    )
    unassessed_evidence = evidence.model_copy(update={
        "evidence_id": "unassessed", "chunk_id": 8, "doc_id": 18, "title": "Independent source",
    })
    state.results[0].evidence.append(unassessed_evidence)
    state.results[0].nli_scores = {
        "left": {"entailment": 0.91, "contradiction": 0.03, "neutral": 0.06},
        "unassessed": {"entailment": 0.88, "contradiction": 0.02, "neutral": 0.10},
    }
    unassessed = ClaimEvidenceLink(
        claim_id="a", evidence_ids=["unassessed"], document_ids=[18], chunk_ids=[8],
        evidence_text=unassessed_evidence.text, verdict="SUPPORTED",
        nli_scores={"entailment": 0.88}, verification_status="scored",
    )
    state.claim_traces = [ClaimTrace(
        claim_id="a", original_position=1, claim_text=state.results[0].claim_text,
        relevance_score=0.9, selection_status="selected", evaluation_status="completed",
        evidence=[evidence, unassessed_evidence], verdict="SUPPORTED",
        nli_scores=state.results[0].nli_scores, nli_evidence_links=[compatible, unassessed],
    )]

    report = unescape(render_report(state))
    assert "Claim-level NLI support with compatible research-question eligibility" in report
    assert "Claim-level NLI verdict: SUPPORTED" in report
    assert "Eligibility status: compatible" in report
    assert "eligible for a research-question finding: Yes" in report
    assert "Eligibility status: not_assessed" in report
    assert "NLI verification result only; research-question eligibility not assessed; not a confirmed question-eligible finding." in report
    assert "evidence_id: unassessed · doc_id: 18 · chunk_id: 8" in report
    assert "entailment 0.880" in report


def test_legacy_claim_trace_without_links_is_conservatively_not_assessed(state: ReportState) -> None:
    evidence = state.results[0].evidence[0]
    state.claim_traces = [ClaimTrace(
        claim_id="a", original_position=1, claim_text=state.results[0].claim_text,
        relevance_score=0.9, selection_status="selected", evaluation_status="completed",
        evidence=[evidence], verdict="SUPPORTED", nli_scores={"left": {"entailment": 0.9}},
    )]
    report = unescape(render_report(state))
    assert "Eligibility status: not_assessed" in report
    assert "NLI verification result only; research-question eligibility not assessed" in report
    assert "Claim-level NLI support with compatible research-question eligibility" not in report


@pytest.mark.parametrize("status", ["incompatible", "incomplete", "unknown"])
def test_noncompatible_eligibility_statuses_are_not_promoted(status: str) -> None:
    from src.report.markdown import claim_evidence_display

    link = ClaimEvidenceLink(
        claim_id="c1", evidence_ids=["ev1"], document_ids=[1], chunk_ids=[2],
        source_identity=EvidenceSourceIdentity(
            source_key="passage:1:ev1:2", identity_level="passage",
            document_ids=[1], evidence_ids=["ev1"], chunk_ids=[2],
        ),
        verdict="SUPPORTED", eligibility_status=status,
        eligibility_source="research_source_trace",
    )
    display = claim_evidence_display(link)
    assert display["eligibility_status"] == status
    assert display["research_question_eligible"] == "No"


def test_report_reads_heldout_metrics_from_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(markdown, "REPO_ROOT", tmp_path)
    state = ReportState(question="Question")
    assert "claim verification accuracy is unavailable" in render_report(state)
    results = tmp_path / "results"
    results.mkdir()
    (results / "e2e_final_heldout.json").write_text(json.dumps({
        "evaluated_claims": 4, "accuracy": .75, "accuracy_wilson_95_ci": [.3, .95],
    }), encoding="utf-8")
    assert "75.0% (3/4, Wilson 95% CI 30.0%–95.0%)" in render_report(state)


def test_no_generated_urls(state: ReportState) -> None:
    report = render_report(state)
    assert "http" not in report.casefold()
    assert "URLs are unavailable for SciFact documents." in report


def test_save_report(state: ReportState, tmp_path: Path) -> None:
    directory = tmp_path / "reports"
    path = save_report(state, dir=directory)
    assert path.parent == directory and path.suffix == ".md"
    assert path.read_text(encoding="utf-8") == render_report(state)
    assert path.with_suffix(".trace.json").is_file()


def test_trace_v3_adds_conflicts_and_analysis_without_mutating_state(state: ReportState) -> None:
    state.conflict_analysis = ConflictAnalysis(
        eligible=9, scored=4, budget_skipped=2, failed=3, scope_unknown=4,
        same_claim_scored=2, cross_claim_scored=2, cross_unavailable=True, claims_skipped=1,
    )
    before = state.model_dump(mode="json")

    legacy = serialize_trace_v2(state)
    current = serialize_trace_v3(state)

    assert legacy["schema_version"] == 2
    assert "conflicts" not in legacy and "conflict_analysis" not in legacy
    assert legacy.get("conflicts", []) == []
    assert legacy.get("conflict_analysis") is None
    assert current["schema_version"] == 3
    assert current["conflicts"] == [state.conflicts[0].model_dump(mode="json")]
    assert current["conflicts"][0] == {
        "claim_id_a": "a", "claim_id_b": "b", "evidence_ids": ["left", "right"],
        "explanation": "Fixture",
        "scores": {"topic_similarity": 0.8, "a_to_b": 0.9, "b_to_a": 0.7},
        "kind": "cross_claim", "scope": "unknown",
    }
    assert current["conflict_analysis"] == {
        "eligible": 9, "scored": 4, "budget_skipped": 2, "failed": 3,
        "scope_unknown": 4, "same_claim_scored": 2, "cross_claim_scored": 2,
        "cross_unavailable": True, "claims_skipped": 1,
    }
    current_without_v3_fields = {
        key: value for key, value in current.items()
        if key not in {"planner_source", "planner_fallback_reason", "conflicts", "conflict_analysis"}
    }
    assert {
        **current_without_v3_fields, "schema_version": 2,
        "conflicts": None, "conflict_analysis": None,
    } == {
                **legacy, "conflicts": None, "conflict_analysis": None,
            }
    assert state.model_dump(mode="json") == before


def test_trace_v3_empty_conflicts_are_explicit_and_analysis_unavailable() -> None:
    payload = serialize_trace_v3(ReportState(question="Question"))

    assert payload["schema_version"] == 3
    assert payload["planner_source"] == "not_run"
    assert payload["planner_fallback_reason"] is None
    assert payload["conflicts"] == []
    assert payload["conflict_analysis"] is None


def test_fallback_source_is_explicit_in_trace_and_report() -> None:
    state = ReportState(
        question="Question?",
        planner_source="deterministic_fallback",
        planner_fallback_reason="ResearchQuestionScopeError",
    )

    payload = serialize_trace_v3(state)
    report = render_report(state)

    assert payload["planner_source"] == "deterministic_fallback"
    assert payload["planner_fallback_reason"] == "ResearchQuestionScopeError"
    assert "- Planner source: deterministic&#95;fallback" in report
    assert "- Planner fallback reason: ResearchQuestionScopeError" in report


def test_run_trace_persistence_preserves_claim_lineage_and_scores(state: ReportState, tmp_path: Path) -> None:
    trace_evidence = state.results[0].evidence[0].model_copy(update={"sent_end": 4, "rerank_score": 0.93})
    state.claim_traces = [
        ClaimTrace(
            claim_id="claim-0001", original_position=1, claim_text="The treatment helps.",
            relevance_score=0.91, selection_status="selected", evaluation_status="completed",
            evidence=[trace_evidence],
            nli_scores={"left": {"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08}},
            verdict="SUPPORTED", final_verdict="SUPPORTED",
        ),
        ClaimTrace(
            claim_id="claim-0002", original_position=2, claim_text="The treatment cures all disease.",
            relevance_score=0.22, selection_status="excluded",
            exclusion_reason="below_relevance_threshold:0.220000<0.600000",
        ),
    ]
    state.citation_status = "skipped"
    state.citation_skip_reason = "draft_insufficient_evidence_has_no_answer"
    state.question_answerability = "insufficient_evidence"
    state.planner_source = "deterministic_fallback"
    state.planner_fallback_reason = "ResearchQuestionDistinctnessError"
    state.draft = DraftState(status="insufficient_evidence", reason="No matching evidence")
    path = save_report(state, dir=tmp_path / "reports")
    saved = json.loads(path.with_suffix(".trace.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == 3
    assert saved["planner_source"] == "deterministic_fallback"
    assert saved["planner_fallback_reason"] == "ResearchQuestionDistinctnessError"
    assert saved["question"] == state.question
    assert saved["sub_questions"] == state.sub_questions
    assert [claim["claim_id"] for claim in saved["claims"]] == ["claim-0001", "claim-0002"]
    assert saved["claims"][0]["original_position"] == 1
    assert saved["claims"][0]["evidence"][0]["doc_id"] == 12
    assert saved["claims"][0]["evidence"][0]["chunk_id"] == 3
    assert saved["claims"][0]["evidence"][0]["sent_start"] == 2
    assert saved["claims"][0]["evidence"][0]["sent_end"] == 4
    assert saved["claims"][0]["evidence"][0]["retrieval_score"] == 0.8
    assert saved["claims"][0]["evidence"][0]["rerank_score"] == 0.93
    assert saved["claims"][0]["nli_scores"]["left"] == {
        "entailment": 0.9, "contradiction": 0.02, "neutral": 0.08,
    }
    assert saved["claims"][0]["verdict"] == "SUPPORTED"
    assert saved["claims"][0]["final_verdict"] == "SUPPORTED"
    assert saved["claims"][1]["exclusion_reason"].startswith("below_relevance_threshold:")
    assert saved["citation"] == {
        "status": "skipped",
        "skip_reason": "draft_insufficient_evidence_has_no_answer",
        "checks": [check.model_dump(mode="json") for check in state.citation_checks],
    }
    assert saved["draft_status"] == "insufficient_evidence"
    assert saved["question_answerability"] == "insufficient_evidence"
    assert saved["question_answerability_source"] == "draft status; not independently adjudicated"
    assert saved["conflicts"] == [item.model_dump(mode="json") for item in state.conflicts]
    assert saved["conflict_analysis"] is None
