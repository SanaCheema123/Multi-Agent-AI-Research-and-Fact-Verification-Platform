"""Verify LLM JSON and citation handling without network calls."""

import json
from secrets import token_urlsafe
from unittest.mock import patch

import pytest
from pydantic import BaseModel, field_validator

from scripts.try_llm import demo
from src.agents.claim_extractor import ExtractionResult, extract_claims
from src.agents.drafter import draft_answer
from src.agents.planner import ResearchPlanResponse, plan, plan_research_question
from src.agents.structured import LLMValidationError, request_json
from src.evidence_facet_extraction import PassageFacet, PassageFacetExtraction, extract_evidence_facets
from src.config import Settings
from src.llm_client import LLMError, generate
from src.schemas import Evidence, EvidenceSourceIdentity, QuestionFacet, ResearchQuestionSpec


def test_planner_parses_three_questions() -> None:
    questions = [
        "How was supplementation studied?",
        "What fracture findings were reported?",
        "What evidence describes fracture reduction?",
    ]
    with patch("src.agents.structured.generate", return_value=json.dumps({"sub_questions": questions})) as llm:
        assert plan("Does supplementation reduce fractures?") == questions
    assert llm.call_args.kwargs["json_mode"] is True


def test_planner_rejects_too_few_questions() -> None:
    with patch("src.agents.structured.generate", return_value='{"sub_questions":["One question?"]}'):
        with pytest.raises(LLMValidationError, match="PlanResponse"):
            plan("Does supplementation reduce fractures?")


def test_ollama_receives_schema_object_and_planner_response_is_validated() -> None:
    question = "Does vitamin D reduce fractures?"
    response = json.dumps({
        "sub_questions": [
            "How was vitamin D studied in relation to fractures?",
            "What fracture findings were reported?",
            "What evidence links vitamin D with fractures?",
        ],
        "research_question_spec": {"original_question": question},
    })
    with (
        patch("src.llm_client.load_settings", return_value=Settings(llm_provider="ollama")),
        patch("src.llm_client.requests.post") as post,
    ):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"response": response}
        result = plan_research_question(question)

    payload = post.call_args.kwargs["json"]
    assert payload["format"] == ResearchPlanResponse.model_json_schema()
    assert "Do not return the schema itself" in payload["system"]
    assert "$defs" in payload["system"] and "$ref" in payload["system"]
    assert result.research_question_spec.original_question == question
    assert len(result.sub_questions) == 3


def test_ollama_receives_five_required_facet_keys_and_preserves_provenance() -> None:
    from src.evidence_facet_extraction import FacetProposalExtraction

    source = EvidenceSourceIdentity(
        source_key="study:22", document_ids=[22], evidence_ids=["chunk_8"], chunk_ids=[8]
    )
    passage = "Adults received vitamin D."
    facets = {name: {
        "presence": "unreported",
        "span_id": None,
    } for name in (
        "population", "intervention", "comparator", "outcome", "study_design",
    )}
    facets["intervention"] = {
        "presence": "present",
        "span_id": "span_0001",
    }
    response = json.dumps({"facets": facets})

    with (
        patch("src.llm_client.load_settings", return_value=Settings(llm_provider="ollama")),
        patch("src.llm_client.requests.post") as post,
    ):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"response": response}
        question_spec = ResearchQuestionSpec(
            original_question="Did participants receive vitamin D?",
            intervention=QuestionFacet(
                requirement="required", original_wording="vitamin D", normalized_value="vitamin D",
            ),
        )
        result = extract_evidence_facets(passage, source, question_spec=question_spec)

    format_schema = post.call_args.kwargs["json"]["format"]
    system_prompt = post.call_args.kwargs["json"]["system"]
    facets_schema = format_schema["properties"]["facets"]
    proposal_schema = format_schema["$defs"]["FacetProposal"]
    assert set(facets_schema["properties"]) == {
        "population", "intervention", "comparator", "outcome", "study_design",
    }
    assert facets_schema["required"] == [
        "population", "intervention", "comparator", "outcome", "study_design",
    ]
    assert facets_schema["additionalProperties"] is False
    assert proposal_schema["required"] == ["presence"]
    assert proposal_schema["properties"]["presence"]["enum"] == [
        "present", "ambiguous", "unreported",
    ]
    assert proposal_schema["properties"]["span_id"]["anyOf"] == [
        {"type": "string"}, {"type": "null"},
    ]
    presence_branches = proposal_schema["anyOf"]
    assert len(presence_branches) == 3
    assert [branch["properties"]["presence"]["enum"] for branch in presence_branches] == [
        ["present"], ["ambiguous"], ["unreported"],
    ]
    assert presence_branches[0]["properties"]["span_id"]["type"] == "string"
    assert presence_branches[2]["properties"]["span_id"]["type"] == "null"
    assert presence_branches[0]["required"] == ["presence", "span_id"]
    assert presence_branches[1]["required"] == ["presence", "span_id"]
    assert presence_branches[2]["required"] == ["presence"]
    assert proposal_schema["additionalProperties"] is False
    assert "Do not produce, copy, paraphrase, or reconstruct source wording" in system_prompt
    assert "application resolves span_id to the original passage text" in system_prompt
    assert "For unreported facets, omit span_id or set it to JSON null" in system_prompt
    assert "application derives a present facet's original wording, supporting quote, and normalized_value" in system_prompt
    assert format_schema["required"] == ["facets"]
    assert "EvidenceSourceIdentity" not in format_schema["$defs"]
    assert result.source_identity == source
    observation = result.observations["intervention"]
    assert observation.original_wording == observation.normalized_value == "vitamin D"
    assert observation.supporting_quote == passage
    assert passage[observation.supporting_span_start:observation.supporting_span_end] == passage


def test_ollama_format_uses_the_supplied_schema_object() -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    with (
        patch("src.llm_client.load_settings", return_value=Settings(llm_provider="ollama")),
        patch("src.llm_client.requests.post") as post,
    ):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"response": '{"answer":"ok"}'}
        assert generate("Return an answer.", json_mode=True, json_schema=schema) == '{"answer":"ok"}'

    assert post.call_args.kwargs["json"]["format"] is schema


@pytest.mark.parametrize(("provider", "response"), [
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}),
    ("groq", {"choices": [{"message": {"content": "{}"}}]}),
])
def test_json_schema_does_not_change_gemini_or_groq_payloads(provider: str, response: dict) -> None:
    settings = Settings(
        llm_provider=provider,
        gemini_api_key="fixture-key",
        groq_api_key="fixture-key",
    )
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    with (
        patch("src.llm_client.load_settings", return_value=settings),
        patch("src.llm_client.requests.post") as post,
    ):
        post.return_value.status_code = 200
        post.return_value.json.return_value = response
        assert generate(
            "Return JSON.", system="Use an object.", json_mode=True, json_schema=schema
        ) == "{}"

    payload = post.call_args.kwargs["json"]
    if provider == "gemini":
        assert payload["generationConfig"] == {"responseMimeType": "application/json"}
        assert payload["systemInstruction"] == {"parts": [{"text": "Use an object."}]}
        assert "format" not in payload
    else:
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["messages"][0] == {"role": "system", "content": "Use an object."}
        assert "format" not in payload


@pytest.mark.parametrize(("schema", "raw"), [
    (ResearchPlanResponse, json.dumps(ResearchPlanResponse.model_json_schema())),
    (ResearchPlanResponse, '{"sub_questions":["Only one?"]}'),
    (PassageFacetExtraction, json.dumps({
        "source_identity": {
            "source_key": "study:22", "document_ids": [22], "evidence_ids": ["chunk_8"],
        },
        "facets": {
            name: {"presence": "unreported"}
            for name in ("population", "intervention", "comparator", "outcome")
        },
    })),
    (PassageFacetExtraction, json.dumps({
        "source_identity": {
            "source_key": "study:22", "document_ids": [22], "evidence_ids": ["chunk_8"],
        },
        "facets": {
            name: "unreported"
            for name in ("population", "intervention", "comparator", "outcome", "study_design")
        },
    })),
    (PassageFacetExtraction, json.dumps({
        "source_identity": {
            "source_key": "study:22", "document_ids": [22], "evidence_ids": ["chunk_8"],
        },
        "facets": {
            name: {"presence": "unreported"}
            for name in ("population", "intervention", "comparator", "outcome", "study_design")
        },
        "unexpected": True,
    })),
])
def test_structured_requests_reject_schema_echo_and_invalid_shapes(schema, raw: str) -> None:
    with patch("src.agents.structured.generate", return_value=raw):
        with pytest.raises(LLMValidationError):
            request_json(schema, "input", "instruction", preview=False)


def test_facet_validation_error_retains_bounded_structured_diagnostics(caplog) -> None:
    source = {
        "source_key": "study:22",
        "document_ids": [22],
        "evidence_ids": ["chunk_8"],
    }
    passage = "FULL_SENSITIVE_PASSAGE_TEXT"
    facets = {
        name: {
            "presence": "present",
            "original_wording": None,
            "normalized_value": "value",
            "supporting_quote": passage,
        }
        for name in ("population", "intervention", "comparator", "outcome", "study_design")
    }
    raw = json.dumps({"source_identity": source, "facets": facets})
    caplog.set_level("DEBUG", logger="src.agents.structured")

    with patch("src.agents.structured.generate", return_value=raw):
        with pytest.raises(LLMValidationError) as error:
            request_json(
                PassageFacetExtraction, passage, "Extract passage facets.", preview=False,
            )

    details = error.value.validation_details
    assert len(details) == 5
    assert {detail.path for detail in details} == {
        ("facets", "population"),
        ("facets", "intervention"),
        ("facets", "comparator"),
        ("facets", "outcome"),
        ("facets", "study_design"),
    }
    assert all(detail.error_type == "value_error" for detail in details)
    assert all("Present facets require original wording" in detail.message for detail in details)
    assert all(detail.context["error"] in detail.message for detail in details)
    assert all(detail.attempt == 1 for detail in details)
    assert passage not in repr(details)
    assert passage not in caplog.text
    assert "validation details" not in str(error.value)


def test_validation_diagnostics_redact_credentials(caplog) -> None:
    secret = "fixture-sensitive-credential"

    class SensitiveValue(BaseModel):
        value: str

        @field_validator("value")
        @classmethod
        def reject_value(cls, value: str) -> str:
            raise ValueError(f"Rejected credential: {value}")

    caplog.set_level("DEBUG", logger="src.agents.structured")
    with (
        patch("src.agents.structured.generate", return_value=json.dumps({"value": secret})),
        patch(
            "src.agents.structured.load_settings",
            return_value=Settings(gemini_api_key=secret),
        ),
        pytest.raises(LLMValidationError) as error,
    ):
        request_json(SensitiveValue, "safe input", "Validate the value.")

    assert secret not in str(error.value)
    assert secret not in repr(error.value.validation_details)
    assert secret not in caplog.text
    assert "[REDACTED]" in repr(error.value.validation_details)


@pytest.mark.parametrize("invalid", ["not JSON", '{"claims":"a string rather than an array"}'])
def test_claim_extractor_repairs_invalid_output_once(invalid: str) -> None:
    repaired = '{"claims":["Vitamin D supplementation reduced fractures."]}'
    with patch("src.agents.structured.generate", side_effect=[invalid, repaired]) as llm:
        assert extract_claims("Vitamin D supplementation reduced fractures.").claims == [
            "Vitamin D supplementation reduced fractures."
        ]
    assert llm.call_count == 2
    assert (
        llm.call_args_list[0].kwargs["json_schema"]
        is llm.call_args_list[1].kwargs["json_schema"]
    )
    assert json.loads(llm.call_args.args[0])["invalid_output"] == invalid


def test_claim_extractor_stops_after_one_failed_repair() -> None:
    with patch("src.agents.structured.generate", return_value='{"claims":42}') as llm:
        with pytest.raises(LLMValidationError, match="after one repair"):
            extract_claims("Vitamin D supplementation reduced fractures.")
    assert llm.call_count == 2


def test_claim_extractor_keeps_valid_claims_and_reports_rejections() -> None:
    good = "Vitamin D supplementation reduced fractures."
    response = json.dumps({"claims": ["It reduced fractures.", good, good.lower(), " ", 42]})
    with patch("src.agents.structured.generate", return_value=response) as llm:
        result = extract_claims(good)
    assert result.claims == [good]
    assert result.accepted_count == 1
    assert result.rejected_count == 4
    assert result.warning == "Kept 1 claims and rejected 4."
    assert [(item.index, item.reason) for item in result.rejected_claims] == [
        (0, "pronoun"), (2, "duplicate"), (3, "empty"), (4, "other"),
    ]
    assert result.rejected_claims[0].preview == "It reduced fractures."
    assert llm.call_count == 1


def test_claim_extractor_allows_demonstrative_noun_phrase() -> None:
    claim = "These concentrations of vitamin D correlated with fracture risk."
    with patch("src.agents.structured.generate", return_value=json.dumps({"claims": [claim]})):
        result = extract_claims(claim)
    assert result.claims == [claim]
    assert not result.rejected_claims


def test_claim_extractor_rejects_subject_it_with_safe_diagnostic() -> None:
    credential = token_urlsafe()
    claim = f"It reduced fractures. {credential} " + ("x" * 150) + "beyond-preview"
    with (
        patch("src.agents.structured.generate", return_value=json.dumps({"claims": [claim]})),
        patch("src.agents.structured.load_settings", return_value=Settings(gemini_api_key=credential)),
        pytest.raises(LLMValidationError, match=r"Claim\[0\] \(pronoun\)") as error,
    ):
        extract_claims("Example passage.")
    detail = str(error.value)
    assert "It reduced fractures. [REDACTED]" in detail
    assert credential not in detail and "beyond-preview" not in detail


def test_claim_extractor_can_disable_subject_check() -> None:
    claim = "It reduced fractures."
    with patch("src.agents.structured.generate", return_value=json.dumps({"claims": [claim]})):
        result = extract_claims(claim, reject_unresolved_subjects=False)
    assert result.claims == [claim]


def test_claim_extractor_accepts_empty_claims_without_repair() -> None:
    with patch("src.agents.structured.generate", return_value='{"claims":[]}') as llm:
        result = extract_claims("No relevant findings were reported.")
    assert result == ExtractionResult(claims=[], status="no_claims")
    assert llm.call_count == 1


def test_claim_extractor_accepts_fenced_json_without_repair() -> None:
    response = '```json\n{"claims":["Vitamin D supplementation reduced fractures."]}\n```'
    with patch("src.agents.structured.generate", return_value=response) as llm:
        result = extract_claims("Vitamin D supplementation reduced fractures.")
    assert result == ExtractionResult(
        claims=["Vitamin D supplementation reduced fractures."], status="ok"
    )
    assert llm.call_count == 1


def test_incomplete_json_reports_redacted_bounded_preview_after_repair() -> None:
    credential = token_urlsafe()
    incomplete = '{"claims": ["'
    repaired = incomplete + credential + ("x" * 500) + "beyond-preview"
    with (
        patch("src.agents.structured.generate", side_effect=[incomplete, repaired]) as llm,
        patch("src.agents.structured.load_settings", return_value=Settings(gemini_api_key=credential)),
        pytest.raises(LLMValidationError, match="after one repair") as error,
    ):
        extract_claims("Example passage.")
    assert llm.call_count == 2
    detail = str(error.value)
    assert "initial: json_invalid; repaired: json_invalid" in detail
    assert incomplete in detail and "[REDACTED]" in detail
    assert credential not in detail and "beyond-preview" not in detail


def test_evidence_claim_extraction_uses_chunk_sentences() -> None:
    evidence = _example_evidence()
    with patch(
        "src.agents.structured.generate", return_value=json.dumps({"claims": [evidence.text]})
    ) as llm:
        assert extract_claims(evidence_chunks=[evidence]).claims == [evidence.text]
    assert json.loads(llm.call_args.args[0])["evidence"][0]["text"] == evidence.text


def _example_evidence() -> Evidence:
    return Evidence(
        evidence_id="chunk_8", chunk_id=8, doc_id=10, title="Trial", sent_start=0,
        text="Vitamin D supplementation reduced fractures.", retrieval_score=0.8,
    )


def test_drafter_formats_known_citations_and_rejects_unknown_ids() -> None:
    evidence = _example_evidence()
    good = {"sentences": [{"text": evidence.text, "chunk_ids": [8]}]}
    bad = {"sentences": [{"text": evidence.text, "chunk_ids": [99]}]}
    with patch("src.agents.structured.generate", side_effect=[json.dumps(good), json.dumps(bad)]):
        draft = draft_answer("Does vitamin D reduce fractures?", [evidence])
        assert draft.answer == f"{evidence.text} [8]"
        assert draft.status == "ok"
        assert draft.reason is None
        invalid = draft_answer("Does vitamin D reduce fractures?", [evidence])
        assert invalid.answer == evidence.text
        assert invalid.sentences[0].chunk_ids == []
        assert invalid.sentences[0].rejected_chunk_ids == [99]


def test_drafter_accepts_exact_risedronate_response() -> None:
    text = (
        "Treatment with 5 mg/d of risedronate, compared with placebo, decreased the cumulative incidence "
        "of new vertebral fractures by 41 % (95% confidence interval [CI], 18%-58%) "
        "over 3 years (11.3 % vs 16.3%; P= .003)."
    )
    evidence = _example_evidence().model_copy(update={"chunk_id": 12264, "text": text})
    payload = json.dumps({"sentences": [{"text": text, "chunk_ids": [12264]}]})
    with patch("src.agents.structured.generate", return_value=payload) as llm:
        result = draft_answer("Does risedronate reduce the risk of vertebral fractures?", [evidence])
    llm.assert_called_once()
    assert result.answer == f"{text} [12264]"
    assert result.sentences[0].chunk_ids == [12264]
    assert not result.sentences[0].rejected_chunk_ids


def test_drafter_repairs_inline_citation_once_and_keeps_scientific_abbreviations() -> None:
    text = "The study reported 11.3% vs. 16.3% (e.g. in Fig. 2, P= .003)."
    bad = json.dumps({"sentences": [{"text": text + " [8]", "chunk_ids": [8]}]})
    fixed = json.dumps({"sentences": [{"text": text, "chunk_ids": [8, 99]}]})
    with patch("src.agents.structured.generate", side_effect=[bad, fixed]) as llm:
        result = draft_answer("What was recorded?", [_example_evidence()])
    assert llm.call_count == 2
    assert result.answer == f"{text} [8]"
    assert result.sentences[0].rejected_chunk_ids == [99]


@pytest.mark.parametrize(("text", "ids", "path"), [
    ("The first finding was reported. The second differed.", [8], "sentences.0.text"),
    ("The finding [8] was reported.", [8], "sentences.0.text"),
    ("The finding was reported.", ["8"], "sentences.0.chunk_ids.0"),
])
def test_drafter_persistent_schema_error_is_bounded_and_located(text, ids, path) -> None:
    payload = json.dumps({"sentences": [{"text": text, "chunk_ids": ids}]})
    with (
        patch("src.agents.structured.generate", return_value=payload) as llm,
        pytest.raises(LLMValidationError, match="after one repair") as error,
    ):
        draft_answer("What was recorded?", [_example_evidence()])
    assert llm.call_count == 2
    assert f"{path}:" in str(error.value)
    assert text not in str(error.value)


def test_drafter_repairs_trailing_commas_without_changing_strings() -> None:
    evidence = _example_evidence().model_copy(update={"chunk_id": 196})
    payload = r'{"sentences": [{"text": "The marker \",}\" was recorded.", "chunk_ids": [196],},]}'
    with patch("src.agents.structured.generate", return_value=payload) as llm:
        draft = draft_answer("What was recorded?", [evidence])
    assert draft.answer == 'The marker ",}" was recorded. [196]'
    llm.assert_called_once()


@pytest.mark.parametrize("payload", ['{"sentences": [{"chunk_ids": [196],}', '{"sentences": [,]}'])
def test_drafter_rejects_broken_json(payload: str) -> None:
    with (
        patch("src.agents.structured.generate", return_value=payload),
        pytest.raises(LLMValidationError, match=r"DraftResponse.*json_invalid"),
    ):
        draft_answer("What was recorded?", [_example_evidence()])


def test_drafter_returns_insufficient_evidence_result() -> None:
    with patch("src.agents.structured.generate", return_value='{"sentences":[]}'):
        draft = draft_answer("Does vitamin D improve sleep?", [_example_evidence()])
    assert draft.answer is None
    assert draft.status == "insufficient_evidence"
    assert draft.reason


def test_demo_extracts_from_chunks_when_draft_has_no_answer(capsys: pytest.CaptureFixture[str]) -> None:
    evidence = _example_evidence().model_dump()
    with (
        patch("scripts.try_llm.load_settings", return_value=Settings()),
        patch("scripts.try_llm.plan", return_value=["What outcome was studied?"]),
        patch("scripts.try_llm.search", return_value=[evidence]),
        patch("scripts.try_llm.rerank", return_value=[evidence]),
        patch("src.agents.structured.generate", return_value='{"sentences":[]}'),
        patch(
            "scripts.try_llm.extract_claims",
            return_value=ExtractionResult(claims=[], status="no_claims"),
        ) as extract,
    ):
        demo("Does vitamin D improve sleep?")

    extract.assert_called_once_with(evidence_chunks=[evidence])
    output = capsys.readouterr().out
    assert "insufficient_evidence: The supplied evidence" in output
    assert "Extracted claims" in output
    assert "no_claims: No extractable claims were found." in output


def test_provider_retries_429_and_503_with_exponential_backoff() -> None:
    with (
        patch("src.llm_client.load_settings", return_value=Settings()),
        patch("src.llm_client.requests.post") as post,
        patch("src.llm_client.sleep") as sleep,
    ):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"response": "{}"}
        post.side_effect = [
            type("Response", (), {"status_code": 429})(),
            type("Response", (), {"status_code": 503})(),
            post.return_value,
        ]
        assert generate("Return JSON.", json_mode=True) == "{}"
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]
    assert post.call_args.kwargs["json"]["format"] == "json"


def test_missing_api_key_fails_before_network_call() -> None:
    with (
        patch("src.llm_client.load_settings", return_value=Settings(llm_provider="gemini")),
        patch("src.llm_client.requests.post") as post,
    ):
        with pytest.raises(LLMError, match="GEMINI_API_KEY"):
            generate("Example")
    post.assert_not_called()


def test_gemini_uses_native_rest_json_mode() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key=token_urlsafe())
    with (
        patch("src.llm_client.load_settings", return_value=settings),
        patch("src.llm_client.requests.post") as post,
    ):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "internal", "thought": True}, {"text": "{}"}]}}]
        }
        assert generate("Return JSON.", system="Use an object.", json_mode=True) == "{}"

    assert post.call_args.args[0] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    )
    request = post.call_args.kwargs
    assert "x-goog-api-key" in request["headers"]
    assert request["allow_redirects"] is False
    assert request["json"]["generationConfig"] == {"responseMimeType": "application/json"}
