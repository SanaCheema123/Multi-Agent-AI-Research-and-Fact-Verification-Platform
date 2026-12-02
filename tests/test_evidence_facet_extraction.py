import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.agents import structured
from src.agents.structured import LLMValidationError
from src.evidence_facet_extraction import (
    FacetProposalExtraction, PassageFacet, PassageFacetExtraction, _candidate_spans,
    extract_evidence_facets,
)
from src.evidence_eligibility import assess_evidence_eligibility
from src.schemas import EvidenceSourceIdentity, QuestionFacet, ResearchQuestionSpec


PASSAGE = (
    "We randomized older adults to receive vitamin D alone or placebo. "
    "The primary outcome was hip-fracture incidence."
)
FAILED_SMOKE_PASSAGES = {
    6655: (
        "The compliance to VD supplementation is lower in subjects without osteoporosis or fragility fractures. "
        "Primary prevention measures should be more actively implemented."
    ),
    7610: (
        "CONTEXT Alendronate sodium reduces fracture risk in postmenopausal women who have vertebral fractures, "
        "but its effects on fracture risk have not been studied for women without vertebral fractures.   \n "
        "OBJECTIVE To test the hypothesis that 4 years of alendronate would decrease the risk of clinical and "
        "vertebral fractures in women who have low bone mineral density (BMD) but no vertebral fractures.   \n "
        "DESIGN Randomized, blinded, placebo-controlled trial."
    ),
}


def identity(doc=22, study="trial-22", evidence="chunk_8"):
    return EvidenceSourceIdentity(source_key=f"study:{study}", study_id=study,
                                  document_ids=[doc], evidence_ids=[evidence], chunk_ids=[8])


def extraction(source=None, **updates):
    source = source or identity()
    vals = {
        "population": PassageFacet(presence="present", original_wording="older adults",
                                   normalized_value="older adults", supporting_quote="randomized older adults"),
        "intervention": PassageFacet(presence="present", original_wording="vitamin D alone",
                                     normalized_value="vitamin d", supporting_quote="vitamin D alone"),
        "comparator": PassageFacet(presence="present", original_wording="placebo",
                                   normalized_value="placebo", supporting_quote="or placebo"),
        "outcome": PassageFacet(presence="present", original_wording="hip-fracture incidence",
                                normalized_value="hip fracture incidence",
                                supporting_quote="primary outcome was hip-fracture incidence"),
        "study_design": PassageFacet(presence="present", original_wording="randomized",
                                     normalized_value="randomized", supporting_quote="We randomized"),
    }
    vals.update(updates)
    return PassageFacetExtraction(source_identity=source, facets=vals)


def proposal_from_extraction(response, passage=PASSAGE):
    spans = _candidate_spans(passage)
    return FacetProposalExtraction(facets={
        name: {
            "presence": facet.presence,
            "span_id": next((span["span_id"] for span in spans
                             if facet.supporting_quote and facet.supporting_quote in span["text"]), None),
        }
        for name, facet in response.facets.items()
    })


def spec_for(facet, value):
    fields = {name: QuestionFacet() for name in (
        "population", "intervention", "comparator", "outcome", "study_design",
    )}
    fields[facet] = QuestionFacet(
        requirement="required", original_wording=value, normalized_value=value,
    )
    return ResearchQuestionSpec(original_question=f"Study {value}.", **fields)


def call(response=None, passage=PASSAGE, source=None):
    response = response or extraction(source)
    question_spec = ResearchQuestionSpec(original_question="Fixture question.")
    for name, facet in response.facets.items():
        if facet.presence == "present" and facet.normalized_value:
            setattr(question_spec, name, QuestionFacet(
                requirement="required", original_wording=facet.original_wording,
                normalized_value=facet.normalized_value,
            ))
    with patch("src.evidence_facet_extraction.request_json",
               return_value=proposal_from_extraction(response, passage)):
        return extract_evidence_facets(passage, source or identity(), question_spec=question_spec)


def sparse_extraction(**updates):
    vals = {name: PassageFacet(
        presence="unreported", original_wording=None, normalized_value=None, supporting_quote=None,
    ) for name in (
        "population", "intervention", "comparator", "outcome", "study_design")}
    vals.update(updates)
    return extraction(**vals)


def provider_payload(source, facet_updates=None, passage=PASSAGE):
    spans = _candidate_spans(passage)
    facets = {
        name: {
            "presence": "unreported",
            "span_id": None,
        }
        for name in ("population", "intervention", "comparator", "outcome", "study_design")
    }
    if facet_updates:
        for name, item in facet_updates.items():
            presence = item["presence"]
            span_id = item.get("span_id")
            phrase = item.get("span_text", item.get("source_phrase", item.get(
                "original_wording", item.get("supporting_quote"))))
            if span_id is None and phrase is not None:
                span_id = next((span["span_id"] for span in spans
                                if phrase in span["text"]), None)
            facets[name] = {
                "presence": presence,
                "span_id": span_id if presence != "unreported" else None,
            }
    return {"facets": facets}


def stored_chunk(chunk_id):
    corpus = json.loads(
        (Path(__file__).parents[1] / "data" / "scifact_chunks.json").read_text(encoding="utf-8")
    )
    return next(item for item in corpus if item["chunk_id"] == chunk_id)


@pytest.mark.parametrize(
    ("chunk_id", "span_id"),
    [
        (6655, "span_0001"),
        (7610, "span_0002"),
    ],
)
def test_previous_live_span_failures_resolve_to_exact_selected_source_spans(
    chunk_id, span_id,
):
    passage = FAILED_SMOKE_PASSAGES[chunk_id]
    source = EvidenceSourceIdentity(
        source_key=f"passage:fixture:chunk_{chunk_id}",
        identity_level="passage",
        document_ids=[9555784 if chunk_id == 6655 else 11246427],
        evidence_ids=[f"chunk_{chunk_id}"],
        chunk_ids=[chunk_id],
    )
    payload = provider_payload(source, {
        "intervention": {
            "presence": "present",
            "span_id": span_id,
        },
    }, passage=passage)
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        target = "VD supplementation" if chunk_id == 6655 else "alendronate"
        result = extract_evidence_facets(passage, source, question_spec=spec_for("intervention", target))

    observation = result.observations["intervention"]
    assert observation.presence == "present"
    assert observation.original_wording == observation.normalized_value == target
    assert observation.supporting_quote == _candidate_spans(passage)[int(span_id[-4:]) - 1]["text"]
    assert passage[observation.supporting_span_start:observation.supporting_span_end] == (
        observation.supporting_quote
    )
    assert observation.supporting_quote in passage


def test_present_facet_with_missing_selection_is_rejected():
    payload = provider_payload(identity(), {
        "population": {"presence": "present", "span_id": None},
    })
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets(PASSAGE, identity())
    assert any("Present and ambiguous facets require a span_id" in d.message
               for d in error.value.validation_details)


def test_unreported_facet_cannot_select_an_unsupported_span():
    payload = provider_payload(identity())
    payload["facets"]["outcome"]["span_id"] = "span_0002"
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets(PASSAGE, identity())
    assert any("Unreported facets cannot select a span_id" in d.message
               for d in error.value.validation_details)


def test_unreported_facet_may_omit_span_selection():
    payload = provider_payload(identity())
    payload["facets"]["population"].pop("span_id")
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        result = extract_evidence_facets(PASSAGE, identity())
    observation = result.observations["population"]
    assert observation.presence == "unreported"
    assert observation.normalized_value is None
    assert observation.supporting_quote is None


def test_repeated_sentence_text_keeps_distinct_stable_offsets():
    passage = "Vitamin D was studied. Vitamin D was studied."
    spans = _candidate_spans(passage)
    assert spans[0]["text"] == spans[1]["text"]
    assert spans[0]["span_id"] != spans[1]["span_id"]
    payload = provider_payload(identity(), {
        "intervention": {
            "presence": "present",
            "span_id": spans[1]["span_id"],
        },
    }, passage=passage)
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        result = extract_evidence_facets(passage, identity(), question_spec=spec_for("intervention", "Vitamin D"))
    observation = result.observations["intervention"]
    assert observation.supporting_span_start == spans[1]["start"]
    assert observation.supporting_span_end == spans[1]["end"]
    assert passage[observation.supporting_span_start:observation.supporting_span_end] == spans[1]["text"]


def test_positive_vitamin_d_alone_and_exact_quote_identity():
    result = call()
    assert result.observations["intervention"].original_wording == "vitamin D"
    assert result.observations["intervention"].normalized_value == "vitamin D"
    observation = result.observations["intervention"]
    assert observation.supporting_quote == "We randomized older adults to receive vitamin D alone or placebo."
    assert result.passage_text[observation.supporting_span_start:observation.supporting_span_end] == observation.supporting_quote
    assert result.document_id == 22 and result.evidence_id == "chunk_8"
    assert result.source_identity.study_id == "trial-22"


def test_vitamin_d_plus_calcium_is_kept_distinct():
    passage = "Participants received vitamin D plus calcium."
    obs = sparse_extraction(intervention=PassageFacet(
        presence="present", original_wording="vitamin D plus calcium",
        normalized_value="vitamin d plus calcium", supporting_quote=passage))
    result = call(obs, passage)
    assert result.observations["intervention"].normalized_value == "vitamin D plus calcium"
    assert result.observations["intervention"].original_wording == "vitamin D plus calcium"
    assert result.observations["intervention"].original_wording != "vitamin D alone"


def test_missing_comparator_is_unreported_not_inferred():
    passage = "Adults received vitamin D supplementation."
    obs = sparse_extraction(intervention=PassageFacet(
        presence="present", original_wording="vitamin D supplementation",
        normalized_value="vitamin d", supporting_quote="vitamin D supplementation"))
    result = call(obs, passage)
    assert result.observations["comparator"].presence == "unreported"
    assert result.observations["comparator"].normalized_value is None


def test_hip_fracture_and_general_fracture_remain_distinct():
    passage = "The study recorded any fracture."
    obs = sparse_extraction(outcome=PassageFacet(presence="present", original_wording="any fracture",
                                          normalized_value="any fracture",
                                          supporting_quote="recorded any fracture"))
    result = call(obs, passage)
    assert result.observations["outcome"].normalized_value == "any fracture"


def test_long_sentence_derives_concise_exact_value_and_keeps_full_quote():
    passage = (
        "In this multicentre randomized study, 412 postmenopausal participants received "
        "vitamin D supplementation for three years, with outcomes assessed at follow-up."
    )
    source = identity()
    payload = provider_payload(source, {
        "intervention": {"presence": "present", "span_id": "span_0001"},
    }, passage=passage)
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        candidate = extract_evidence_facets(
            passage, source, question_spec=spec_for("intervention", "vitamin D supplementation"),
        )
    observation = candidate.observations["intervention"]
    assert observation.original_wording == "vitamin D supplementation"
    assert observation.normalized_value == "vitamin D supplementation"
    assert observation.supporting_quote == passage
    assert passage[observation.supporting_span_start:observation.supporting_span_end] == passage


def test_semantically_similar_but_nonidentical_wording_stays_unresolved_for_eligibility():
    passage = "Participants received vitamin D supplementation."
    source = identity()
    payload = provider_payload(source, {
        "intervention": {"presence": "present", "span_id": "span_0001"},
    }, passage=passage)
    question_spec = spec_for("intervention", "cholecalciferol")
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        extracted = extract_evidence_facets(passage, source, question_spec=question_spec)
    observation = extracted.observations["intervention"]
    assert observation.presence == "ambiguous"
    assert observation.original_wording is None
    assert observation.normalized_value is None
    assert observation.supporting_quote == passage
    assessment = assess_evidence_eligibility(question_spec, extracted)
    intervention = next(item for item in assessment.facet_assessments if item.facet == "intervention")
    assert intervention.status == "unknown"
    assert assessment.status == "unknown"


def test_multiple_possible_values_preserve_ambiguous_state():
    passage = "The study enrolled men and women with osteoporosis."
    source = identity()
    payload = provider_payload(source, {
        "population": {"presence": "present", "span_id": "span_0001"},
    }, passage=passage)
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        candidate = extract_evidence_facets(
            passage, source, question_spec=spec_for("population", "men"),
        )
    observation = candidate.observations["population"]
    assert observation.presence == "ambiguous"
    assert observation.original_wording is None
    assert observation.normalized_value is None
    assert observation.supporting_quote == passage


def test_unsupported_normalization_is_not_invented():
    passage = "Participants received vitamin D supplementation."
    source = identity()
    payload = provider_payload(source, {
        "intervention": {"presence": "present", "span_id": "span_0001"},
    }, passage=passage)
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        candidate = extract_evidence_facets(
            passage, source, question_spec=spec_for("intervention", "calcifediol"),
        )
    observation = candidate.observations["intervention"]
    assert observation.presence == "ambiguous"
    assert observation.original_wording is None
    assert observation.normalized_value is None
    assert observation.supporting_quote == passage


def test_unknown_population_is_unreported():
    obs = extraction(population=PassageFacet(
        presence="unreported", original_wording=None, normalized_value=None, supporting_quote=None,
    ))
    result = call(obs)
    assert result.observations["population"].presence == "unreported"


def test_production_extraction_accepts_explicit_unreported_facets():
    passage = "This passage reports no details about the requested facets."
    source = identity()
    payload = provider_payload(source)
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        result = extract_evidence_facets(passage, source, question_spec=spec_for("intervention", "vitamin D"))
    assert result.source_identity == source
    assert all(observation.presence == "unreported" for observation in result.observations.values())
    assert all(observation.original_wording is None for observation in result.observations.values())
    assert all(observation.normalized_value is None for observation in result.observations.values())
    assert all(observation.supporting_quote is None for observation in result.observations.values())


def test_production_extraction_uses_selected_exact_span_for_ambiguous_facets():
    passage = "The participant category may have included older adults."
    source = identity()
    payload = provider_payload(source, {
        "population": {
            "presence": "ambiguous",
            "supporting_quote": "may have included older adults",
        },
    }, passage=passage)
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        result = extract_evidence_facets(passage, source)
    observation = result.observations["population"]
    assert observation.presence == "ambiguous"
    assert observation.original_wording is None and observation.normalized_value is None
    assert observation.supporting_quote == passage
    assert passage[observation.supporting_span_start:observation.supporting_span_end] == observation.supporting_quote


def test_production_prompt_emphasizes_required_keys_without_relaxing_quote_rules():
    source = identity()
    captured = {}

    def capture_request(schema, prompt, system, **kwargs):
        captured.update(schema=schema, prompt=prompt, system=system, kwargs=kwargs)
        return proposal_from_extraction(extraction(source), PASSAGE)

    with patch("src.evidence_facet_extraction.request_json", side_effect=capture_request):
        extract_evidence_facets(PASSAGE, source)

    system = captured["system"]
    assert captured["schema"] is FacetProposalExtraction
    assert "presence and span_id only" in system
    assert "Do not produce, copy, paraphrase, or reconstruct source wording" in system
    assert "application resolves span_id to the original passage text, exact supporting quote, and source offsets" in system
    assert "For unreported facets, omit span_id or set it to JSON null" in system
    assert "application derives a present facet's original wording, supporting quote, and normalized_value" in system
    assert "Never infer a facet from outside knowledge" in system
    assert "supporting quote" in system
    assert '"candidate_spans"' in captured["prompt"]


def test_production_extraction_rejects_missing_presence():
    source = identity()
    payload = provider_payload(source)
    del payload["facets"]["population"]["presence"]
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets("A passage with no reported facets.", source)
    assert any(
        "Field required" in detail.message or "presence" in detail.message
        for detail in error.value.validation_details
    )
    assert any(detail.path[:2] == ("facets", "population") for detail in error.value.validation_details)


@pytest.mark.parametrize("field", ["original_wording", "normalized_value", "supporting_quote"])
def test_facet_text_fields_reject_null_string(field):
    fields = {
        "presence": "unreported",
        "original_wording": None,
        "normalized_value": None,
        "supporting_quote": None,
    }
    fields[field] = "null"
    with pytest.raises(ValidationError, match="Use JSON null"):
        PassageFacet.model_validate(fields)


def test_normalized_value_cannot_introduce_unsupported_facet_terms():
    with pytest.raises(ValidationError, match="only use terms supported by original wording"):
        PassageFacet(
            presence="present",
            original_wording="VD supplementation",
            normalized_value="osteoporosis",
            supporting_quote="VD supplementation",
        )


def test_validation_failure_keeps_safe_details_without_raw_response(caplog):
    source = identity()
    secret_response_value = "private-model-output-should-not-be-logged"
    payload = provider_payload(source, {
        "population": {
            "presence": "present",
            "span_id": secret_response_value,
            "normalized_value": "adults",
        },
    })
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        with caplog.at_level(logging.DEBUG, logger="src.agents.structured"):
            with pytest.raises(LLMValidationError) as error:
                extract_evidence_facets(PASSAGE, source)

    assert error.value.validation_details
    assert any(detail.path == ("facets", "population", "span_id")
               for detail in error.value.validation_details)
    assert "does not identify a candidate span" in str(error.value.validation_details)
    assert secret_response_value not in str(error.value)
    assert secret_response_value not in caplog.text


@pytest.mark.parametrize(
    ("chunk_id", "facet", "wording", "normalized_value", "quote"),
    [
        (6651, "intervention", "VD supplementation", "osteoporosis", "VD supplementation"),
        (6652, "outcome", "prior fragility fractures", "alendronate", "prior fragility fractures"),
    ],
)
def test_model_cannot_supply_normalized_values(
    chunk_id, facet, wording, normalized_value, quote,
):
    corpus = json.loads(
        (Path(__file__).parents[1] / "data" / "scifact_chunks.json").read_text(encoding="utf-8")
    )
    chunk = next(item for item in corpus if item["chunk_id"] == chunk_id)
    assert chunk["doc_id"] == 9555784
    assert quote in chunk["text"]
    source = EvidenceSourceIdentity(
        source_key=f"passage:9555784:chunk_{chunk_id}:{chunk_id}",
        identity_level="passage",
        document_ids=[9555784],
        evidence_ids=[f"chunk_{chunk_id}"],
        chunk_ids=[chunk_id],
    )
    payload = provider_payload(source, {
        facet: {
            "presence": "present",
            "span_text": wording,
        },
    }, passage=chunk["text"])
    payload["facets"][facet]["normalized_value"] = normalized_value
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets(chunk["text"], source)
    assert any(detail.path[-1] == "normalized_value" for detail in error.value.validation_details)


@pytest.mark.parametrize(
    ("chunk_id", "original_wording"),
    [
        (196, "vitamin D insufficiency and deficiency"),
        (195, "windowpane glass"),
        (6655, "subjects without osteoporosis or fragility fractures"),
        (
            6651,
            "45.83% of the osteoporotic patients, 27.27% of the osteopenic ones and "
            "15.15% of the women with normal BMD",
        ),
    ],
)
def test_free_form_source_phrase_is_forbidden_from_model_output(chunk_id, original_wording):
    chunk = stored_chunk(chunk_id)
    source = EvidenceSourceIdentity(
        source_key=f"passage:{chunk['doc_id']}:chunk_{chunk_id}:{chunk_id}",
        identity_level="passage",
        document_ids=[chunk["doc_id"]],
        evidence_ids=[f"chunk_{chunk_id}"],
        chunk_ids=[chunk_id],
    )
    payload = provider_payload(source, {
        "population": {
            "presence": "present",
            "span_id": "span_0001",
            "normalized_value": "unsupported",
        },
    })
    payload["facets"]["population"]["source_phrase"] = f"paraphrase {original_wording}"
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets(chunk["text"], source)
    assert any(
        detail.error_type == "extra_forbidden"
        and detail.path[-1] == "source_phrase"
        for detail in error.value.validation_details
    )


@pytest.mark.parametrize(
    ("facet", "wording", "quote"),
    [
        (
            "population",
            "osteoporotic patients, osteopenic ones and women with normal BMD",
            "A history of fragility fractures was present in 45.83% of the osteoporotic patients, "
            "27.27% of the osteopenic ones and 15.15% of the women with normal BMD.",
        ),
    ],
)
def test_chunk_6651_rejects_model_supplied_unlisted_span_id(facet, wording, quote):
    corpus = json.loads(
        (Path(__file__).parents[1] / "data" / "scifact_chunks.json").read_text(encoding="utf-8")
    )
    chunk = next(item for item in corpus if item["chunk_id"] == 6651)
    assert chunk["doc_id"] == 9555784
    assert quote in chunk["text"]
    source = EvidenceSourceIdentity(
        source_key="passage:9555784:chunk_6651:6651",
        identity_level="passage",
        document_ids=[9555784],
        evidence_ids=["chunk_6651"],
        chunk_ids=[6651],
    )
    payload = provider_payload(source, {
        facet: {
            "presence": "present",
            "span_id": "span_9999",
            "normalized_value": wording,
        },
    }, passage=chunk["text"])
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets(chunk["text"], source)
    assert any(
        detail.path == ("facets", facet, "span_id")
        and "does not identify a candidate span" in detail.message
        for detail in error.value.validation_details
    )


def test_chunk_6651_accepts_short_verbatim_facet_phrases_and_quotes():
    corpus = json.loads(
        (Path(__file__).parents[1] / "data" / "scifact_chunks.json").read_text(encoding="utf-8")
    )
    chunk = next(item for item in corpus if item["chunk_id"] == 6651)
    source = EvidenceSourceIdentity(
        source_key="passage:9555784:chunk_6651:6651",
        identity_level="passage",
        document_ids=[9555784],
        evidence_ids=["chunk_6651"],
        chunk_ids=[6651],
    )
    payload = provider_payload(source, {
        "population": {
            "presence": "present",
            "span_text": "osteoporotic patients",
            "normalized_value": "osteoporotic patients",
        },
        "intervention": {
            "presence": "present",
            "span_text": "VD supplementation",
            "normalized_value": "VD supplementation",
        },
    }, passage=chunk["text"])
    with patch.object(structured, "generate", return_value=json.dumps(payload)):
        question_spec = ResearchQuestionSpec(
            original_question="Fixture question.",
            population=QuestionFacet(requirement="required", original_wording="osteoporotic patients",
                                     normalized_value="osteoporotic patients"),
            intervention=QuestionFacet(requirement="required", original_wording="VD supplementation",
                                       normalized_value="VD supplementation"),
        )
        result = extract_evidence_facets(chunk["text"], source, question_spec=question_spec)

    assert result.source_identity == source
    for facet in ("population", "intervention"):
        observation = result.observations[facet]
        assert observation.normalized_value in observation.original_wording
        assert observation.original_wording in observation.supporting_quote
        assert observation.supporting_quote in chunk["text"]
        assert (
            chunk["text"][observation.supporting_span_start:observation.supporting_span_end]
            == observation.supporting_quote
        )


@pytest.mark.parametrize("presence", ["unreported", "ambiguous"])
def test_unresolved_facets_require_null_wording_and_normalized_value(presence):
    facet = PassageFacet(
        presence=presence, original_wording=None, normalized_value=None,
        supporting_quote="unclear wording" if presence == "ambiguous" else None,
    )
    assert facet.original_wording is None
    assert facet.normalized_value is None
    with pytest.raises(
        ValidationError,
        match="Unresolved facets cannot have original wording or a normalized value",
    ):
        PassageFacet(
            presence=presence, original_wording="unsupported wording",
            normalized_value=None, supporting_quote="unclear wording" if presence == "ambiguous" else None,
        )
    with pytest.raises(
        ValidationError,
        match="Unresolved facets cannot have original wording or a normalized value",
    ):
        PassageFacet(
            presence=presence, original_wording=None, normalized_value="inferred value",
            supporting_quote="unclear wording" if presence == "ambiguous" else None,
        )


@pytest.mark.parametrize("wording", [None, ""])
def test_present_facets_reject_missing_null_or_empty_original_wording(wording):
    with pytest.raises(ValidationError):
        PassageFacet(
            presence="present",
            original_wording=wording,
            normalized_value="vitamin D",
            supporting_quote="vitamin D",
        )


def test_present_facets_reject_missing_original_wording():
    with pytest.raises(
        ValidationError,
        match="Present facets require original wording and a supporting quote",
    ):
        PassageFacet(
            presence="present",
            normalized_value="vitamin D",
            supporting_quote="vitamin D",
        )


def test_present_facets_accept_exact_wording_and_quote():
    facet = PassageFacet(
        presence="present",
        original_wording="vitamin D",
        normalized_value="vitamin D",
        supporting_quote="vitamin D",
    )
    assert facet.original_wording in facet.supporting_quote


def test_present_facet_accepts_null_when_normalization_is_not_safe():
    facet = PassageFacet(
        presence="present",
        original_wording="25OHD",
        normalized_value=None,
        supporting_quote="25OHD",
    )
    assert facet.presence == "present"
    assert facet.normalized_value is None


def test_present_facets_still_require_coherent_wording_and_quote():
    with pytest.raises(ValidationError, match="Original wording must be preserved in the supporting quote"):
        PassageFacet(
            presence="present",
            original_wording="vitamin D",
            normalized_value="vitamin D",
            supporting_quote="placebo",
        )


def test_placebo_does_not_imply_randomization_and_explicit_design_is_retained():
    passage = "Participants received placebo in a controlled study."
    obs = extraction(
        source=identity(),
        population=PassageFacet(
            presence="unreported", original_wording=None, normalized_value=None, supporting_quote=None,
        ),
        intervention=PassageFacet(
            presence="unreported", original_wording=None, normalized_value=None, supporting_quote=None,
        ),
        comparator=PassageFacet(
            presence="present", original_wording="placebo",
            normalized_value="placebo", supporting_quote="received placebo",
        ),
        outcome=PassageFacet(
            presence="unreported", original_wording=None, normalized_value=None, supporting_quote=None,
        ),
        study_design=PassageFacet(
            presence="unreported", original_wording=None, normalized_value=None, supporting_quote=None,
        ),
    )
    result = call(obs, passage)
    assert result.observations["study_design"].presence == "unreported"
    explicit = extraction().facets["study_design"]
    assert explicit.normalized_value == "randomized"


def test_selected_quote_is_always_resolved_from_the_current_passage():
    passage = "We randomized participants to receive vitamin D alone or placebo."
    payload = provider_payload(identity(), {
        "population": {"presence": "present", "span_text": "participants", "normalized_value": "participants"},
    }, passage=passage)
    with patch("src.agents.structured.generate", return_value=json.dumps(payload)):
        result = extract_evidence_facets(passage, identity())
    observation = result.observations["population"]
    assert observation.supporting_quote in passage
    assert passage[observation.supporting_span_start:observation.supporting_span_end] == (
        observation.supporting_quote
    )


def test_source_identity_is_taken_from_trusted_input_and_spanning_documents_are_rejected():
    source = identity()
    result = call(source=source)
    assert result.source_identity == source
    multiple = EvidenceSourceIdentity(source_key="group", identity_level="study", study_id="shared",
                                     study_id_verified=True, document_ids=[1, 2],
                                     evidence_ids=["a"], chunk_ids=[])
    with pytest.raises(ValueError, match="exactly one passage"):
        extract_evidence_facets(PASSAGE, multiple)


def test_malformed_output_and_provider_failure_propagate_without_fabrication():
    with pytest.raises(ValidationError):
        PassageFacetExtraction(source_identity=identity(), facets={})
    with patch("src.evidence_facet_extraction.request_json", side_effect=LLMValidationError("bad schema")):
        with pytest.raises(LLMValidationError):
            extract_evidence_facets(PASSAGE, identity())
    with patch("src.evidence_facet_extraction.request_json", side_effect=RuntimeError("provider down")):
        with pytest.raises(RuntimeError, match="provider down"):
            extract_evidence_facets(PASSAGE, identity())


def test_empty_model_response_is_reported_as_a_structured_validation_failure():
    with patch("src.agents.structured.generate", return_value=""):
        with pytest.raises(LLMValidationError) as error:
            extract_evidence_facets(PASSAGE, identity())
    assert error.value.validation_details
    assert any(detail.error_type == "json_invalid" for detail in error.value.validation_details)


def test_two_passages_keep_observations_and_identity_separate():
    first_id, second_id = identity(), identity(23, "trial-23", "chunk_9")
    first = call(extraction(source=first_id), source=first_id)
    second = call(extraction(source=second_id), source=second_id)
    assert first.source_identity != second.source_identity
    assert first.observations is not second.observations
    assert first.document_id != second.document_id
