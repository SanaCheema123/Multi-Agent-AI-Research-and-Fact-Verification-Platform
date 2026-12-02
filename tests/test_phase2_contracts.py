import json

import pytest
from pydantic import ValidationError

from src.report import serialize_trace_v2
from src.schemas import (
    ClaimEvidenceLink, ClaimTrace, Evidence, EvidenceFacetObservation,
    EvidenceSourceIdentity, EvidenceSourceTrace, QuestionFacet,
    QuestionAnswerabilityAssessment, ResearchQuestionSpec, ReportState,
)


def identity(doc=1, evidence="ev-1", *, study=None, verified=False, publication=None):
    return EvidenceSourceIdentity(
        source_key=f"passage:{doc}:{evidence}", identity_level="passage",
        study_id=study, study_id_verified=verified, publication_id=publication,
        document_ids=[doc], evidence_ids=[evidence], chunk_ids=[doc],
    )


def test_document_identity_does_not_establish_shared_study():
    first = identity(1, "a")
    same_document = identity(1, "b")
    other_document = identity(2, "c", publication="pmid:55")
    assert not first.same_verified_study(same_document)
    assert not first.same_verified_study(other_document)
    assert identity(1, "a", study="trial-7", verified=True).same_verified_study(
        identity(2, "b", study="trial-7", verified=True)
    )
    assert not identity(1, "a", study="trial-7", verified=False).same_verified_study(
        identity(2, "b", study="trial-7", verified=True)
    )


def test_study_level_identity_requires_verified_study_identifier():
    with pytest.raises(ValidationError, match="verified study_id"):
        EvidenceSourceIdentity(
            source_key="study:unverified", identity_level="study", study_id="trial-x",
            document_ids=[1], evidence_ids=["ev"],
        )


def test_evidence_candidate_span_contract_and_source_trace():
    source = identity()
    quote = "older adults"
    observation = EvidenceFacetObservation(
        original_wording=quote, normalized_value="older adults", supporting_quote=quote,
        supporting_span_start=7, supporting_span_end=19,
    )
    trace = EvidenceSourceTrace(
        source_identity=source, passage_text="1234567older adults", extraction_status="completed",
        observations={"population": observation}, eligibility_status="compatible",
        eligibility_reasons=["Required facets matched within this source."], passed_to_drafting=True,
        draft_decision="included_compatible",
        draft_decision_reason="Included because the assessor marked this passage compatible.",
    )
    restored = EvidenceSourceTrace.model_validate_json(trace.model_dump_json())
    assert restored.source_identity.document_ids == [1]
    assert restored.observations["population"].supporting_quote == quote
    assert restored.passage_text == "1234567older adults"
    assert restored.observations["population"].supporting_span_end == 19
    assert restored.passed_to_drafting is True
    with pytest.raises(ValidationError, match="exact quote"):
        EvidenceFacetObservation(
            original_wording=quote, normalized_value="older adults", supporting_quote=quote,
            supporting_span_start=7, supporting_span_end=20,
        )


def test_trace_distinguishes_extraction_failure_and_rejects_ineligible_draft_input():
    failed = EvidenceSourceTrace(source_identity=identity(), extraction_status="failed",
                                 extraction_failure="structured response invalid")
    assert failed.eligibility_status == "not_assessed"
    with pytest.raises(ValidationError, match="Only compatible"):
        EvidenceSourceTrace(source_identity=identity(), passage_text="Evidence.",
                            extraction_status="completed", eligibility_status="incompatible",
                            eligibility_reasons=["Explicit mismatch."],
                            passed_to_drafting=True, draft_decision="excluded_incompatible",
                            draft_decision_reason="Incompatible.")


def test_claim_evidence_link_uses_exact_nli_evidence_not_draft_citation():
    source = identity()
    evidence = Evidence(evidence_id="ev-1", chunk_id=1, doc_id=1, title="Study",
                        sent_start=0, text="Evidence", retrieval_score=0.8)
    link = ClaimEvidenceLink(claim_id="c1", source_identity=source,
                             evidence_ids=["ev-1"], verdict="SUPPORTED")
    trace = ClaimTrace(claim_id="c1", original_position=1, claim_text="Claim.",
                       evidence=[evidence], verdict="SUPPORTED", nli_evidence_links=[link])
    assert trace.nli_evidence_links[0].evidence_ids == ["ev-1"]
    with pytest.raises(ValidationError, match="must reference evidence stored"):
        other_source = identity(2, "other")
        other_link = ClaimEvidenceLink(claim_id="c1", source_identity=other_source,
                                       evidence_ids=["other"], verdict="SUPPORTED")
        ClaimTrace(claim_id="c1", original_position=1, claim_text="Claim.", evidence=[evidence],
                   nli_evidence_links=[other_link])


def test_v2_serialization_adds_phase2_fields_and_preserves_v1_meanings():
    spec = ResearchQuestionSpec(
        original_question="Question?",
        population=QuestionFacet(requirement="required", original_wording="adults"),
    )
    state = ReportState(
        question="Question?", research_question_spec=spec,
        question_answerability="answer_provided",
        question_answerability_assessment=QuestionAnswerabilityAssessment(
            status="not_assessed", question_spec=spec, reason="Fixture only.",
        ),
        evidence_source_traces=[EvidenceSourceTrace(
            source_identity=identity(), extraction_status="failed", extraction_failure="fixture failure",
        )],
    )
    payload = serialize_trace_v2(state)
    restored = json.loads(json.dumps(payload))
    assert restored["schema_version"] == 2
    assert restored["question_answerability"] == "answer_provided"
    assert restored["question_answerability_source"] == "draft status; not independently adjudicated"
    assert restored["research_question_spec"]["original_question"] == "Question?"
    assert restored["evidence_sources"][0]["extraction_status"] == "failed"
    assert restored["question_answerability_assessment"]["status"] == "not_assessed"
    legacy_fields = {"question", "mode", "sub_questions", "claims", "citation", "draft_status",
                     "draft_reason", "question_answerability", "question_answerability_source", "final_answer"}
    assert legacy_fields.issubset(restored)
