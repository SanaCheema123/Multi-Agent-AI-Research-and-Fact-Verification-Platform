import pytest

from src.question_answerability import SupportingClaimVerdict, assess_question_answerability
from src.schemas import (
    EvidenceEligibilityAssessment, EvidenceSourceIdentity, FacetAssessment,
    QuestionFacet, ResearchQuestionSpec,
)


QUESTION = "Does vitamin D alone reduce hip fractures in older adults versus placebo?"
NAMES = ("population", "intervention", "comparator", "outcome", "study_design")


def question(**changes):
    facets = {
        name: QuestionFacet(requirement="required", original_wording=wording,
                            normalized_value=normalized)
        for name, wording, normalized in [
            ("population", "older adults", "older adults"),
            ("intervention", "vitamin D alone", "vitamin d"),
            ("comparator", "placebo", "placebo"),
            ("outcome", "hip fracture incidence", "hip fracture incidence"),
            ("study_design", "randomized trial", "randomized trial"),
        ]
    }
    facets.update(changes)
    return ResearchQuestionSpec(original_question=QUESTION, **facets)


def source(study="trial-a", doc=1):
    return EvidenceSourceIdentity(source_key=f"study:{study}", study_id=study,
                                  document_ids=[doc], evidence_ids=[f"ev-{doc}"], chunk_ids=[doc])


def assessment(spec=None, identity=None, status="compatible", change=None):
    spec, identity = spec or question(), identity or source()
    facets = []
    for name in NAMES:
        state = "match"
        wording = getattr(spec, name).original_wording
        normalized = getattr(spec, name).normalized_value
        if change and name == change[0]:
            state, wording, normalized = change[1], change[2], change[3]
        facets.append(FacetAssessment(
            facet=name, requested=getattr(spec, name), status=state,
            observed_original_wording=wording if state == "match" or state == "mismatch" else None,
            observed_normalized_value=normalized if state in {"match", "mismatch"} else None,
        ))
    return EvidenceEligibilityAssessment(status=status, question_spec=spec,
                                         source_identity=identity, facet_assessments=facets)


def claim(identity, claim_id="c1", verdict="SUPPORTED"):
    return SupportingClaimVerdict(claim_id=claim_id, verdict=verdict,
                                  source_identity=identity, evidence_ids=identity.evidence_ids)


def assess(spec, evidence, claims=()):
    return assess_question_answerability(QUESTION, spec, evidence, list(claims))


def test_fully_compatible_evidence_and_source_linked_support_are_answerable():
    spec, identity = question(), source()
    result = assess(spec, [assessment(spec, identity)], [claim(identity)])
    assert result.status == "answerable"
    assert result.supporting_source == identity
    assert result.supporting_claim_ids == ["c1"]
    assert set(result.required_facets_covered) == set(NAMES)
    assert result.required_facets_missing == []


def test_compatible_evidence_without_supported_nli_remains_unknown():
    spec, identity = question(), source()
    result = assess(spec, [assessment(spec, identity)], [claim(identity, verdict="NEI")])
    assert result.status == "unknown"
    assert result.supporting_claim_ids == []
    assert result.required_facets_missing == []


def test_complete_facets_and_supported_claim_must_share_source():
    spec = question()
    complete = source("complete", 1)
    partial = source("partial", 2)
    incomplete = assessment(
        spec, partial, status="incomplete",
        change=("outcome", "missing", None, None),
    )

    result = assess(
        spec,
        [assessment(spec, complete), incomplete],
        [claim(partial, "partial-support")],
    )

    assert result.status == "unknown"
    assert "no single complete source" in result.reason
    coverage = {item.source_identity.source_key: item for item in result.source_coverage}
    assert coverage[complete.source_key].required_facets_covered == list(NAMES)
    assert coverage[complete.source_key].supporting_claim_ids == []
    assert coverage[partial.source_key].required_facets_unresolved == ["outcome"]
    assert coverage[partial.source_key].supporting_claim_ids == ["partial-support"]
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_supported_claim_from_incomplete_source_remains_incomplete():
    spec, identity = question(), source()
    incomplete = assessment(
        spec, identity, status="incomplete",
        change=("outcome", "missing", None, None),
    )

    result = assess(spec, [incomplete], [claim(identity)])

    assert result.status == "incomplete"
    assert result.supporting_claim_ids == []
    assert result.source_coverage[0].supporting_claim_ids == ["c1"]
    assert result.source_coverage[0].required_facets_unresolved == ["outcome"]


@pytest.mark.parametrize("eligibility", ["incompatible", "not_assessed"])
def test_noncompatible_source_support_cannot_establish_answerability(eligibility):
    spec, identity = question(), source()
    if eligibility == "incompatible":
        item = assessment(
            spec, identity, status="incompatible",
            change=("intervention", "mismatch", "vitamin D plus calcium", "vitamin d plus calcium"),
        )
    else:
        item = EvidenceEligibilityAssessment(
            status="not_assessed", question_spec=spec, source_identity=identity,
            reason="Eligibility was not assessed.",
        )

    result = assess(spec, [item], [claim(identity)])

    assert result.status != "answerable"
    assert result.supporting_claim_ids == []
    assert result.source_coverage[0].eligibility_status == eligibility


def test_many_supported_claims_without_compatible_evidence_are_insufficient():
    spec = question()
    incompatible = assessment(spec, status="incompatible",
                              change=("intervention", "mismatch", "vitamin D plus calcium", "vitamin d plus calcium"))
    claims = [claim(incompatible.source_identity, f"c{i}") for i in range(20)]
    result = assess(spec, [incompatible], claims)
    assert result.status == "insufficient_evidence"
    assert result.supporting_claim_ids == []


@pytest.mark.parametrize("facet", ["comparator", "outcome"])
def test_missing_required_comparator_or_outcome_is_incomplete_not_refuted(facet):
    spec = question()
    item = assessment(spec, status="incomplete", change=(facet, "missing", None, None))
    result = assess(spec, [item])
    assert result.status == "incomplete"
    assert facet in result.required_facets_missing
    assert result.status != "REFUTED"


def test_incompatible_intervention_and_unknown_design_do_not_count_as_answerable():
    spec = question()
    mismatch = assessment(spec, status="incompatible",
                          change=("intervention", "mismatch", "vitamin D plus calcium", "vitamin d plus calcium"))
    assert assess(spec, [mismatch], [claim(mismatch.source_identity)]).status == "insufficient_evidence"
    unknown = assessment(spec, status="unknown", change=("study_design", "unknown", None, None))
    result = assess(spec, [unknown], [claim(unknown.source_identity)])
    assert result.status == "unknown"
    assert "study_design" in result.required_facets_missing


def test_partial_facets_are_preserved_per_source_without_input_order_selection():
    spec = question()
    one = assessment(spec, source("one", 1), status="incomplete",
                     change=("outcome", "missing", None, None))
    two = assessment(spec, source("two", 2), status="incomplete",
                     change=("comparator", "missing", None, None))
    result = assess(spec, [one, two], [claim(one.source_identity, "c-one"), claim(two.source_identity, "c-two")])
    reversed_result = assess(spec, [two, one], [claim(two.source_identity, "c-two"), claim(one.source_identity, "c-one")])
    assert result.status == "incomplete"
    assert reversed_result.status == result.status
    coverage = {item.source_identity.source_key: item.required_facets_unresolved
                for item in result.source_coverage}
    reversed_coverage = {item.source_identity.source_key: item.required_facets_unresolved
                         for item in reversed_result.source_coverage}
    assert reversed_coverage == coverage
    assert result.required_facets_covered == []
    assert result.required_facets_missing == []
    assert [item.required_facets_unresolved for item in result.source_coverage] == [
        ["outcome"], ["comparator"],
    ]
    assert result.supporting_source is None


def test_conflicting_studies_never_merge_coverage_or_claims():
    spec = question()
    a = assessment(spec, source("a", 1), status="incomplete",
                   change=("outcome", "missing", None, None))
    b = assessment(spec, source("b", 2), status="unknown",
                   change=("outcome", "unknown", None, None))
    result = assess(spec, [a, b], [claim(a.source_identity, "c-a"), claim(b.source_identity, "c-b")])
    assert result.required_facets_missing == []
    assert result.source_coverage[0].required_facets_unresolved == ["outcome"]
    assert result.status != "answerable"


def test_empty_evidence_and_identity_mismatch_are_handled():
    spec = question()
    result = assess(spec, [])
    assert result.status == "insufficient_evidence"
    with pytest.raises(ValueError, match="assessed source identity"):
        assess(spec, [assessment(spec)], [claim(source("not-assessed", 90))])
    with pytest.raises(ValueError, match="exact original question"):
        assess_question_answerability("Different question?", spec, [], [])


def test_answerability_keeps_individual_nli_verdicts_unchanged():
    spec, identity = question(), source()
    verdicts = ["SUPPORTED", "NEI", "REFUTED"]
    claims = [claim(identity, f"c{i}", verdict) for i, verdict in enumerate(verdicts)]
    before = [item.verdict for item in claims]
    assess(spec, [assessment(spec, identity)], claims)
    assert [item.verdict for item in claims] == before


def test_opposing_compatible_study_verdicts_are_explicit_conflict():
    spec = question()
    first, second = source("study-a", 1), source("study-b", 2)
    first_claim = claim(first, "same-claim", "SUPPORTED")
    second_claim = claim(second, "same-claim", "REFUTED")
    result = assess(spec, [assessment(spec, first), assessment(spec, second)],
                    [first_claim, second_claim])
    assert result.status == "conflicting_evidence"
    assert len(result.conflicts) == 1
    assert result.conflicts[0].source_identities == [first, second]
    assert result.conflicts[0].claim_id == "same-claim"
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_multiple_complete_sources_are_all_preserved_without_winner_selection():
    spec = question()
    first, second = source("study-a", 1), source("study-b", 2)
    result = assess(spec, [assessment(spec, first), assessment(spec, second)],
                    [claim(first, "c-a"), claim(second, "c-b")])
    assert result.status == "answerable"
    assert result.supporting_source is None
    assert set(result.supporting_claim_ids) == {"c-a", "c-b"}
    assert {item.source_identity.study_id for item in result.source_coverage} == {"study-a", "study-b"}


def test_duplicate_claim_ids_rejected():
    spec, identity = question(), source()
    with pytest.raises(ValueError, match="must be unique"):
        assess(spec, [assessment(spec, identity)], [claim(identity), claim(identity)])


def test_claim_evidence_ids_must_belong_to_assessed_source():
    spec, identity = question(), source()
    with pytest.raises(ValueError, match="belong to the linked source"):
        SupportingClaimVerdict(claim_id="c1", verdict="SUPPORTED",
                               source_identity=identity, evidence_ids=["other-evidence"])
