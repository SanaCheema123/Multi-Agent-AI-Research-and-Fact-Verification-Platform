from src.evidence_eligibility import (
    EvidenceCandidate, EvidenceFacetObservation, assess_evidence_eligibility,
)
from src.schemas import EvidenceSourceIdentity, QuestionFacet, ResearchQuestionSpec


def spec(**changes):
    data = {name: QuestionFacet(requirement="required", original_wording=phrase,
                                normalized_value=value)
            for name, phrase, value in [
                ("population", "older adults", "older adults"),
                ("intervention", "vitamin D alone", "vitamin d"),
                ("comparator", "placebo", "placebo"),
                ("outcome", "hip fracture", "hip fracture"),
                ("study_design", "randomized trial", "randomized trial"),
            ]}
    data.update(changes)
    return ResearchQuestionSpec(original_question="Question?", **data)


def observations(**changes):
    result = {
        "population": ("older adults", "older adults"),
        "intervention": ("vitamin D alone", "vitamin d"),
        "comparator": ("placebo", "placebo"),
        "outcome": ("hip fracture", "hip fracture"),
        "study_design": ("randomized trial", "randomized trial"),
    }
    result.update(changes)
    return {k: (v if isinstance(v, EvidenceFacetObservation) else
                EvidenceFacetObservation(original_wording=v[0], normalized_value=v[1]))
            for k, v in result.items() if v is not None}


def candidate(obs=None, doc=1, eid="e1", identity=True):
    ident = EvidenceSourceIdentity(source_key=f"study:{doc}", study_id=f"s{doc}",
                                   document_ids=[doc], evidence_ids=[eid], chunk_ids=[doc]) if identity else None
    return EvidenceCandidate(source_identity=ident, document_id=doc, evidence_id=eid,
                             chunk_id=doc, observations=obs or observations())


def test_positive_control_and_serialization():
    result = assess_evidence_eligibility(spec(), candidate())
    assert result.status == "compatible"
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert decoded == result
    assert decoded.facet_assessments[0].observed_original_wording == "older adults"


def test_explicit_differences_reject_vitamin_combo_comparator_and_outcome():
    for facet, value in [
        ("intervention", ("vitamin D plus calcium", "vitamin d plus calcium")),
        ("comparator", ("active comparator", "active comparator")),
        ("outcome", ("general fracture", "fracture")),
    ]:
        obs = observations(**{facet: value})
        result = assess_evidence_eligibility(spec(), candidate(obs))
        assert result.status == "incompatible"
        assert next(x for x in result.facet_assessments if x.facet == facet).status == "mismatch"


def test_unspecified_population_and_randomization_are_unresolved():
    obs = observations(population=None, study_design=None)
    obs["study_design"] = EvidenceFacetObservation(
        original_wording="placebo-controlled study")
    result = assess_evidence_eligibility(spec(), candidate(obs))
    assert result.status == "unknown"
    assert next(x for x in result.facet_assessments if x.facet == "population").status == "unknown"
    assert next(x for x in result.facet_assessments if x.facet == "study_design").status == "unknown"


def test_observational_design_mismatches_explicit_rct_requirement():
    obs = observations(study_design=("observational cohort", "observational study"))
    result = assess_evidence_eligibility(spec(), candidate(obs))
    assert result.status == "incompatible"


def test_missing_and_ambiguous_states_are_preserved():
    obs = observations(comparator=EvidenceFacetObservation(presence="absent"),
                       outcome=EvidenceFacetObservation(presence="ambiguous"))
    result = assess_evidence_eligibility(spec(), candidate(obs))
    assert result.status == "incomplete"
    assert next(x for x in result.facet_assessments if x.facet == "comparator").status == "missing"
    assert next(x for x in result.facet_assessments if x.facet == "outcome").status == "unknown"


def test_missing_identity_is_candidate_local_and_never_aggregated():
    one = assess_evidence_eligibility(spec(), candidate(observations(population=None), 1, identity=False))
    two = assess_evidence_eligibility(spec(), candidate(observations(outcome=None), 2, identity=False))
    assert one.source_identity.study_id is None
    assert one.source_identity.source_key != two.source_identity.source_key
    assert one.status == two.status == "unknown"
    assert "population" not in {x.facet for x in one.facet_assessments if x.status == "match"}
    assert "outcome" not in {x.facet for x in two.facet_assessments if x.status == "match"}


def test_eligibility_does_not_change_nli_verdict():
    verdict = "SUPPORTED"
    assessment = assess_evidence_eligibility(
        spec(), candidate(observations(intervention=("vitamin D plus calcium", "vitamin d plus calcium"))))
    assert assessment.status == "incompatible"
    assert verdict == "SUPPORTED"


def test_unknown_and_optional_question_facets_are_not_assumed_compatible():
    qspec = spec(study_design=QuestionFacet(requirement="unknown"))
    result = assess_evidence_eligibility(qspec, candidate())
    assert next(x for x in result.facet_assessments if x.facet == "study_design").status == "not_assessed"
    qspec = spec(population=QuestionFacet(requirement="optional"))
    result = assess_evidence_eligibility(qspec, candidate())
    assert next(x for x in result.facet_assessments if x.facet == "population").status == "not_assessed"
