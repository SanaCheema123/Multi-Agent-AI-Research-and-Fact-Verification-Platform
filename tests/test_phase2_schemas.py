import json

import pytest
from pydantic import ValidationError

from src.schemas import (
    ClaimTrace,
    EvidenceEligibilityAssessment,
    EvidenceSourceIdentity,
    FacetAssessment,
    QuestionAnswerabilityAssessment,
    QuestionFacet,
    ResearchQuestionSpec,
    ReportState,
)


def research_question() -> ResearchQuestionSpec:
    return ResearchQuestionSpec(
        original_question=(
            "Does vitamin D supplementation alone reduce the incidence of hip fractures "
            "in older adults compared with placebo?"
        ),
        population=QuestionFacet(
            requirement="required", original_wording="older adults", normalized_value="older adults"
        ),
        intervention=QuestionFacet(
            requirement="required", original_wording="vitamin D supplementation alone",
            normalized_value="vitamin D supplementation", qualifiers=["alone"],
        ),
        comparator=QuestionFacet(
            requirement="required", original_wording="placebo", normalized_value="placebo"
        ),
        outcome=QuestionFacet(
            requirement="required", original_wording="incidence of hip fractures",
            normalized_value="hip fracture incidence",
        ),
        study_design=QuestionFacet(
            requirement="unknown", original_wording=None, normalized_value=None,
        ),
    )


def source_identity(source_key: str = "study:scifact-123") -> EvidenceSourceIdentity:
    return EvidenceSourceIdentity(
        source_key=source_key, study_id="scifact-123", document_ids=[123],
        evidence_ids=["chunk_10"], chunk_ids=[10],
    )


def matching_facets(spec: ResearchQuestionSpec) -> list[FacetAssessment]:
    return [
        FacetAssessment(
            facet=name, requested=getattr(spec, name), status="match",
            observed_original_wording=getattr(spec, name).original_wording,
            observed_normalized_value=getattr(spec, name).normalized_value,
        )
        for name in ("population", "intervention", "comparator", "outcome")
    ]


def compatible_assessment(
    spec: ResearchQuestionSpec | None = None,
    identity: EvidenceSourceIdentity | None = None,
) -> EvidenceEligibilityAssessment:
    spec = spec or research_question()
    return EvidenceEligibilityAssessment(
        status="compatible", question_spec=spec, source_identity=identity or source_identity(),
        facet_assessments=matching_facets(spec),
    )


def test_question_spec_preserves_original_and_normalized_facet_values() -> None:
    spec = research_question()
    assert spec.original_question == (
        "Does vitamin D supplementation alone reduce the incidence of hip fractures "
        "in older adults compared with placebo?"
    )
    assert spec.intervention.original_wording == "vitamin D supplementation alone"
    assert spec.intervention.normalized_value == "vitamin D supplementation"
    assert spec.intervention.qualifiers == ["alone"]
    assert spec.study_design.requirement == "unknown"


def test_facets_default_to_unknown_and_allow_optional_or_required_states() -> None:
    spec = ResearchQuestionSpec(original_question="A question?")
    assert all(getattr(spec, facet).requirement == "unknown" for facet in (
        "population", "intervention", "comparator", "outcome", "study_design",
    ))
    assert QuestionFacet(requirement="optional", original_wording="adults").requirement == "optional"
    assert QuestionFacet(requirement="required", original_wording="placebo").requirement == "required"


def test_normalized_values_cannot_lose_original_wording() -> None:
    with pytest.raises(ValidationError, match="retain its original wording"):
        QuestionFacet(requirement="required", normalized_value="placebo")
    with pytest.raises(ValidationError, match="retain its original wording"):
        FacetAssessment(
            facet="outcome", requested=QuestionFacet(), status="match",
            observed_normalized_value="hip fracture incidence",
        )


def test_source_identity_prevents_unlinked_multi_document_aggregation() -> None:
    with pytest.raises(ValidationError, match="verified shared study_id"):
        EvidenceSourceIdentity(
            source_key="unverified-group", study_id="study-x",
            document_ids=[1, 2], evidence_ids=["e1", "e2"]
        )
    identity = EvidenceSourceIdentity(
        source_key="study:shared", identity_level="study", study_id="shared-study",
        study_id_verified=True, document_ids=[1, 2],
        evidence_ids=["e1", "e2"], chunk_ids=[3, 4],
    )
    assert identity.document_ids == [1, 2]


@pytest.mark.parametrize(
    ("eligibility", "assessment_status", "facet_status"),
    [
        ("compatible", "match", None),
        ("incompatible", "mismatch", None),
        ("incomplete", "missing", None),
        ("unknown", "unknown", None),
        ("not_assessed", None, "not_assessed"),
    ],
)
def test_evidence_eligibility_statuses_validate(
    eligibility: str, assessment_status: str | None, facet_status: str | None,
) -> None:
    spec = research_question()
    if assessment_status is None:
        facets = []
    elif eligibility == "incompatible":
        facets = matching_facets(spec)
        facets[1] = FacetAssessment(
            facet="intervention", requested=spec.intervention, status="mismatch",
            observed_original_wording="statin treatment", observed_normalized_value="statin",
        )
    elif eligibility == "incomplete":
        facets = matching_facets(spec)
        facets[2] = FacetAssessment(
            facet="comparator", requested=spec.comparator, status="missing",
        )
    elif eligibility == "unknown":
        facets = matching_facets(spec)
        facets[2] = FacetAssessment(
            facet="comparator", requested=spec.comparator, status="unknown",
        )
    else:
        facets = matching_facets(spec)
    assessment = EvidenceEligibilityAssessment(
        status=eligibility, question_spec=spec, source_identity=source_identity(),
        facet_assessments=facets,
    )
    assert assessment.status == eligibility
    if facet_status:
        assert assessment.facet_assessments == []


def test_incompatible_and_incomplete_cannot_be_mislabeled_compatible() -> None:
    spec = research_question()
    mismatch = matching_facets(spec)
    mismatch[1] = FacetAssessment(
        facet="intervention", requested=spec.intervention, status="mismatch",
        observed_original_wording="statin use", observed_normalized_value="statin",
    )
    with pytest.raises(ValidationError, match="match every required facet"):
        EvidenceEligibilityAssessment(
            status="compatible", question_spec=spec, source_identity=source_identity(),
            facet_assessments=mismatch,
        )


def test_answerability_requires_all_required_facets_from_one_compatible_source() -> None:
    spec = research_question()
    evidence = compatible_assessment(spec)
    assessment = QuestionAnswerabilityAssessment(
        status="answerable", question_spec=spec, evidence_assessments=[evidence],
        supporting_source=source_identity(), supporting_claim_ids=["claim-0001"],
        required_facets_covered=["population", "intervention", "comparator", "outcome"],
    )
    assert assessment.status == "answerable"

    with pytest.raises(ValidationError, match="compatible supporting source"):
        QuestionAnswerabilityAssessment(
            status="answerable", question_spec=spec, evidence_assessments=[],
            supporting_source=source_identity(), supporting_claim_ids=["claim-0001"],
            required_facets_covered=["population", "intervention", "comparator", "outcome"],
        )


def test_schema_serialization_round_trip() -> None:
    spec = research_question()
    evidence = compatible_assessment(spec)
    answerability = QuestionAnswerabilityAssessment(
        status="answerable", question_spec=spec, evidence_assessments=[evidence],
        supporting_source=evidence.source_identity, supporting_claim_ids=["claim-0001"],
        required_facets_covered=["population", "intervention", "comparator", "outcome"],
    )
    encoded = json.loads(answerability.model_dump_json())
    restored = QuestionAnswerabilityAssessment.model_validate(encoded)
    assert restored == answerability
    assert restored.evidence_assessments[0].source_identity.evidence_ids == ["chunk_10"]


def test_phase1_trace_json_and_report_state_remain_compatible() -> None:
    phase1_trace = {
        "claim_id": "claim-0001",
        "original_position": 1,
        "claim_text": "The treatment helps.",
        "relevance_score": 0.91,
        "selection_status": "selected",
        "exclusion_reason": None,
        "evaluation_status": "completed",
        "evidence": [],
        "nli_scores": {},
        "verdict": "SUPPORTED",
        "final_verdict": "SUPPORTED",
    }
    sidecar_v1 = {
        "schema_version": 1,
        "question": "Does the treatment help?",
        "mode": "research",
        "sub_questions": ["What happened?"],
        "claims": [phase1_trace],
        "citation": {"status": "skipped", "skip_reason": "no_draft_recorded", "checks": []},
        "draft_status": None,
        "draft_reason": None,
        "question_answerability": "not_assessed",
        "question_answerability_source": "draft status; not independently adjudicated",
        "final_answer": None,
    }
    decoded = json.loads(json.dumps(sidecar_v1))
    trace = ClaimTrace.model_validate(decoded["claims"][0])
    state = ReportState.model_validate({
        "question": decoded["question"], "sub_questions": decoded["sub_questions"],
        "claims": [trace.claim_text], "claim_traces": decoded["claims"],
    })
    assert trace.claim_id == "claim-0001" and trace.final_verdict == "SUPPORTED"
    assert trace.question_facet_assessments == []
    assert trace.evidence_eligibility_assessments == []
    assert state.research_question_spec is None
    assert state.question_answerability_assessment is None
