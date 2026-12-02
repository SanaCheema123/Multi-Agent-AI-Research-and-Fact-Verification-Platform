import json
from unittest.mock import patch

import pytest

from src.agents.planner import (
    DeterministicFallbackPlan,
    ResearchQuestionScopeError,
    plan,
    plan_research_question,
)
from src.llm_client import LLMError


QUESTION = (
    "Does vitamin D supplementation alone reduce the incidence of hip fractures "
    "in older adults compared with placebo?"
)
SUB_QUESTIONS = [
    "What vitamin D regimens were studied in older adults?",
    "How did studies in older adults compare vitamin D with placebo?",
    "What hip fracture outcomes were reported in older adults?",
]


def planner_output(question: str, spec: dict, sub_questions: list[str] | None = None) -> str:
    return json.dumps({
        "sub_questions": SUB_QUESTIONS if sub_questions is None else sub_questions,
        "research_question_spec": {"original_question": question, **spec},
    })


def assert_deterministic_fallback(
    planned: object, question: str, reason: str,
) -> DeterministicFallbackPlan:
    assert isinstance(planned, DeterministicFallbackPlan)
    assert planned.planner_source == "deterministic_fallback"
    assert planned.planner_fallback_reason == reason
    assert planned.sub_questions == [question]
    assert planned.research_question_spec.original_question == question
    for facet_name in ("population", "intervention", "comparator", "outcome", "study_design"):
        facet = getattr(planned.research_question_spec, facet_name)
        assert facet.requirement == "unknown"
        assert facet.original_wording is None
        assert facet.normalized_value is None
        assert facet.qualifiers == []
    return planned


def test_planner_extracts_vitamin_d_alone_placebo_and_hip_fracture() -> None:
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation alone",
            "normalized_value": "vitamin D supplementation", "qualifiers": ["alone"],
        },
        "comparator": {
            "requirement": "required", "original_wording": "placebo", "normalized_value": "placebo",
        },
        "outcome": {
            "requirement": "required", "original_wording": "incidence of hip fractures",
            "normalized_value": "hip fracture incidence",
        },
        "study_design": {"requirement": "unknown"},
    }
    with patch("src.agents.structured.generate", return_value=planner_output(QUESTION, spec)) as llm:
        planned = plan_research_question(QUESTION)

    assert planned.sub_questions == SUB_QUESTIONS
    assert planned.planner_source == "llm"
    parsed = planned.research_question_spec
    assert parsed.original_question == QUESTION
    assert parsed.population.original_wording == "older adults"
    assert parsed.intervention.original_wording == "vitamin D supplementation alone"
    assert parsed.intervention.normalized_value == "vitamin D supplementation"
    assert parsed.intervention.qualifiers == ["alone"]
    assert parsed.comparator.normalized_value == "placebo"
    assert parsed.outcome.normalized_value == "hip fracture incidence"
    assert parsed.study_design.requirement == "unknown"
    assert all("older adults" in item for item in planned.sub_questions)
    prompt = llm.call_args.args[0]
    assert json.loads(prompt)["question"] == QUESTION
    assert "do not assume an RCT" in llm.call_args.kwargs["system"]
    assert "Each sub-question must remain within the original question's scope" in llm.call_args.kwargs["system"]
    assert "Do not repeat or paraphrase the original question or another sub-question" in (
        llm.call_args.kwargs["system"]
    )
    assert "valid is asking about evidence among older adults" in llm.call_args.kwargs["system"]
    assert "a history of falls" in llm.call_args.kwargs["system"]
    assert "do not add placebo or randomized-trial constraints" in llm.call_args.kwargs["system"]
    assert "Each must investigate a materially different evidence aspect" in (
        llm.call_args.kwargs["system"]
    )
    assert llm.call_args.kwargs["json_schema"]["properties"]["sub_questions"]["uniqueItems"] is True
    assert "planner_source" not in llm.call_args.kwargs["json_schema"]["properties"]
    assert "materially different evidence aspect" in (
        llm.call_args.kwargs["json_schema"]["properties"]["sub_questions"]["description"]
    )
    assert "If population is unspecified, keep every sub-question population-neutral" in llm.call_args.kwargs["system"]
    assert "Do not invent a comparator or study design" in llm.call_args.kwargs["system"]
    assert "Do not convert an unknown facet into a required facet" in llm.call_args.kwargs["system"]


def test_duplicate_planner_response_uses_fallback() -> None:
    repeated_question = QUESTION
    response = planner_output(
        repeated_question, {}, [repeated_question, repeated_question, repeated_question]
    )
    with patch("src.agents.structured.generate", return_value=response) as llm:
        planned = plan_research_question(repeated_question)

    assert llm.call_count == 1
    assert_deterministic_fallback(planned, repeated_question, "LLMValidationError")


def test_captured_paraphrase_plan_uses_fallback() -> None:
    question = "Does vitamin D supplementation reduce fracture risk in older adults?"
    sub_questions = [
        "Does vitamin D supplementation have a significant effect on fracture risk in older adults?",
        "Is vitamin D supplementation associated with a reduced risk of fractures in older adults?",
        "Does vitamin D supplementation have a clinically significant impact on fracture risk in older adults?",
    ]
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "fracture risk",
        },
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(
        planned, question, "ResearchQuestionDistinctnessError",
    )


def test_missing_comparator_is_unknown_not_fabricated() -> None:
    question = "Does vitamin D supplementation reduce hip fracture incidence in older adults?"
    sub_questions = [
        "What evidence reports hip fracture incidence among older adults receiving vitamin D supplementation?",
        "What direction of hip fracture findings is reported for vitamin D supplementation in older adults?",
        "What magnitude of hip fracture incidence change is reported among older adults taking vitamin D supplementation?",
    ]
    spec = {
        "population": {"requirement": "required", "original_wording": "older adults",
                       "normalized_value": "older adults"},
        "intervention": {"requirement": "required", "original_wording": "vitamin D supplementation",
                         "normalized_value": "vitamin D supplementation"},
        "outcome": {"requirement": "required", "original_wording": "hip fracture incidence",
                    "normalized_value": "hip fracture incidence"},
    }
    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ) as llm:
        planned = plan_research_question(question)
    parsed = planned.research_question_spec
    assert parsed.comparator.requirement == "unknown"
    assert parsed.comparator.original_wording is None
    assert parsed.comparator.normalized_value is None
    assert parsed.study_design.requirement == "unknown"
    assert parsed.study_design.original_wording is None
    assert parsed.study_design.normalized_value is None
    assert "placebo" not in " ".join(planned.sub_questions).casefold()
    assert not any(term in " ".join(planned.sub_questions).casefold() for term in (
        "randomized", "randomised", "random allocation", "trial",
    ))
    prompt = llm.call_args.kwargs["system"]
    assert "Do not invent a comparator or study design" in prompt
    assert "Do not convert an unknown facet into a required facet" in prompt


@pytest.mark.parametrize("placeholder", ["none", "null", "", "unknown", "not specified"])
def test_absent_comparator_and_study_design_reject_placeholders(placeholder: str) -> None:
    question = "Does vitamin D supplementation reduce fracture risk in older adults?"
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "comparator": {
            "requirement": "unknown", "original_wording": placeholder, "normalized_value": placeholder,
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "fracture risk",
        },
        "study_design": {
            "requirement": "unknown", "original_wording": placeholder, "normalized_value": placeholder,
        },
    }
    sub_questions = [
        "What evidence reports the association between vitamin D supplementation and fracture risk in older adults?",
        "What direction of fracture-risk findings is reported among older adults receiving vitamin D supplementation?",
        "What magnitude of fracture-risk change is reported for older adults taking vitamin D supplementation?",
    ]

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ) as llm:
        planned = plan_research_question(question)

    assert llm.call_count == 1
    assert_deterministic_fallback(planned, question, "LLMValidationError")


def test_absent_comparator_and_study_design_remain_unknown() -> None:
    question = "Does vitamin D supplementation reduce fracture risk in older adults?"
    sub_questions = [
        "What direction of reported fracture-risk findings was observed among older adults receiving vitamin D supplementation?",
        "What magnitude of reported fracture-risk findings was observed among older adults receiving vitamin D supplementation?",
        "Which fracture-risk measurements were observed among older adults receiving vitamin D supplementation?",
    ]
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "fracture risk",
        },
        "comparator": {
            "requirement": "unknown", "original_wording": None, "normalized_value": None,
            "qualifiers": [],
        },
        "study_design": {
            "requirement": "unknown", "original_wording": None, "normalized_value": None,
            "qualifiers": [],
        },
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ) as llm:
        planned = plan_research_question(question)

    assert planned.research_question_spec.original_question == question
    for name in ("comparator", "study_design"):
        facet = getattr(planned.research_question_spec, name)
        assert facet.requirement == "unknown"
        assert facet.original_wording is None
        assert facet.normalized_value is None
        assert facet.qualifiers == []
    prompt = llm.call_args.kwargs["system"]
    assert "Never use the string 'none' as a facet value; use null" in prompt
    assert (
        "{\"requirement\":\"unknown\",\"original_wording\":null,"
        "\"normalized_value\":null,\"qualifiers\":[]}"
    ) in prompt
    assert 'using the strings "none", "null", "", "unknown", or "not specified"' in prompt


def test_latest_live_subgroup_restrictions_use_fallback() -> None:
    question = "Does vitamin D supplementation reduce fracture risk in older adults?"
    sub_questions = [
        "Does vitamin D supplementation reduce fracture risk in older adults with osteoporosis?",
        "Does vitamin D supplementation reduce fracture risk in older adults with a history of falls?",
        "Does vitamin D supplementation reduce fracture risk in older adults with limited mobility?",
    ]
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "fracture risk",
        },
        "comparator": {"requirement": "unknown"},
        "study_design": {"requirement": "unknown"},
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(planned, question, "ResearchQuestionScopeError")


def test_latest_live_subquestions_preserve_older_adult_population_scope() -> None:
    question = "Does vitamin D supplementation reduce fracture risk in older adults?"
    sub_questions = [
        "Does vitamin D supplementation reduce fracture risk in adults?",
        "Does vitamin D supplementation reduce fracture risk in adults with osteoporosis?",
        "Does vitamin D supplementation reduce fracture risk in adults with limited mobility?",
    ]
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "fracture risk",
        },
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(planned, question, "ResearchQuestionScopeError")


def test_missing_population_is_unknown_not_fabricated() -> None:
    question = "Does vitamin D supplementation alone versus placebo reduce hip fracture incidence?"
    sub_questions = [
        "Which vitamin D supplementation regimens were studied?",
        "How were placebo comparisons evaluated for hip fracture incidence?",
        "What hip fracture outcomes were reported?",
    ]
    spec = {
        "intervention": {"requirement": "required", "original_wording": "vitamin D supplementation alone",
                         "normalized_value": "vitamin D supplementation", "qualifiers": ["alone"]},
        "comparator": {"requirement": "required", "original_wording": "placebo",
                       "normalized_value": "placebo"},
        "outcome": {"requirement": "required", "original_wording": "hip fracture incidence",
                    "normalized_value": "hip fracture incidence"},
    }
    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)
    assert planned.research_question_spec.population.requirement == "unknown"
    assert planned.research_question_spec.population.original_wording is None
    subquestions = " ".join(planned.sub_questions).casefold()
    assert not any(term in subquestions for term in (
        "adult", "children", "elderly", "osteoporosis",
    ))


def test_vitamin_d_deficiency_scope_uses_fallback_for_invented_facets() -> None:
    question = "Is vitamin D deficiency associated with increased fracture risk?"
    sub_questions = [
        "Is vitamin D deficiency associated with fracture risk in adults and children?",
        "Does vitamin D supplementation reduce fracture risk in elderly people?",
        "Do randomized placebo-controlled trials show a fracture risk in adults?",
    ]
    spec = {
        "population": {
            "requirement": "optional", "original_wording": "adults, children, elderly people",
            "normalized_value": "adults, children, elderly people",
        },
        "intervention": {
            "requirement": "unknown", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "comparator": {
            "requirement": "required", "original_wording": "placebo", "normalized_value": "placebo",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk", "normalized_value": "fracture risk",
        },
        "study_design": {
            "requirement": "unknown", "original_wording": "randomized trial",
            "normalized_value": "randomized trial",
        },
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(planned, question, "ResearchQuestionScopeError")


def test_explicit_multiple_populations_comparator_and_design_are_preserved() -> None:
    question = (
        "Among adults and children, does vitamin D supplementation reduce fracture risk "
        "compared with placebo in randomized controlled trials?"
    )
    sub_questions = [
        "What evidence reports the association between vitamin D supplementation and fracture risk among adults and children compared with placebo?",
        "What direction of fracture-risk findings was reported for adults and children receiving vitamin D supplementation versus placebo?",
        "What magnitude of fracture-risk change was reported among adults and children receiving vitamin D supplementation compared with placebo?",
    ]
    spec = {
        "population": {
            "requirement": "required", "original_wording": "adults and children",
            "normalized_value": "adults and children",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D supplementation",
            "normalized_value": "vitamin D supplementation",
        },
        "comparator": {
            "requirement": "required", "original_wording": "placebo", "normalized_value": "placebo",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk", "normalized_value": "fracture risk",
        },
        "study_design": {
            "requirement": "required", "original_wording": "randomized controlled trials",
            "normalized_value": "randomized controlled trials",
        },
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert planned.research_question_spec.population.original_wording == "adults and children"
    assert planned.research_question_spec.comparator.normalized_value == "placebo"
    assert planned.research_question_spec.study_design.normalized_value == "randomized controlled trials"


def test_scope_accepts_meaning_preserving_wording_variations() -> None:
    question = (
        "Does vitamin D deficiency increase fracture risk in older adults compared with placebo "
        "in a randomized controlled trial?"
    )
    sub_questions = [
        "What direction of fracture-risk findings was reported for vitamin D deficiency among older adults compared with placebo in the randomized controlled trial?",
        "What magnitude of the fracture-risk difference was reported for deficiency of vitamin D among elderly adults versus placebo in the randomized trial?",
        "Which fracture-risk outcomes were reported for older adults in the vitamin D-deficiency group relative to placebo in the randomized controlled trial?",
    ]
    spec = {
        "population": {
            "requirement": "required", "original_wording": "older adults",
            "normalized_value": "older adults",
        },
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D deficiency",
            "normalized_value": "vitamin D deficient",
        },
        "comparator": {
            "requirement": "required", "original_wording": "placebo", "normalized_value": "placebo",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "risk of fractures",
        },
        "study_design": {
            "requirement": "required", "original_wording": "randomized controlled trial",
            "normalized_value": "randomized controlled trial",
        },
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert planned.research_question_spec.intervention.normalized_value == "vitamin D deficient"
    assert planned.research_question_spec.comparator.normalized_value == "placebo"


@pytest.mark.parametrize(
    ("facet_name", "facet_value"),
    [
        (
            "intervention",
            {
                "requirement": "required", "original_wording": "vitamin D deficiency",
                "normalized_value": "vitamin D supplementation",
            },
        ),
        (
            "population",
            {"requirement": "required", "original_wording": "adults", "normalized_value": "adults"},
        ),
        (
            "comparator",
            {"requirement": "required", "original_wording": "placebo", "normalized_value": "placebo"},
        ),
        (
            "study_design",
            {
                "requirement": "required", "original_wording": "randomized controlled trial",
                "normalized_value": "randomized controlled trial",
            },
        ),
        (
            "comparator",
            {"requirement": "unknown", "original_wording": "placebo", "normalized_value": "placebo"},
        ),
    ],
)
def test_planner_falls_back_on_substitution_or_absent_facet_values(
    facet_name: str,
    facet_value: dict[str, str],
) -> None:
    question = "Is vitamin D deficiency associated with increased fracture risk?"
    sub_questions = [
        "What relationship is reported between vitamin D deficiency and fracture risk?",
        "What fracture risk outcomes are associated with vitamin D deficiency?",
        "What evidence evaluates vitamin D deficiency and increased fracture risk?",
    ]
    spec = {
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D deficiency",
            "normalized_value": "vitamin D deficiency",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fracture risk",
            "normalized_value": "fracture risk",
        },
        facet_name: facet_value,
    }

    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(planned, question, "ResearchQuestionScopeError")


def test_against_protection_wording_does_not_create_comparator_scope() -> None:
    question = "Does vitamin D deficiency protect against fractures?"
    sub_questions = [
        "Does vitamin D deficiency protect against fractures?",
        "How are fractures reported in relation to vitamin D deficiency?",
        "What evidence examines vitamin D deficiency and fractures?",
    ]
    spec = {
        "intervention": {
            "requirement": "required", "original_wording": "vitamin D deficiency",
            "normalized_value": "vitamin D deficiency",
        },
        "outcome": {
            "requirement": "required", "original_wording": "fractures", "normalized_value": "fractures",
        },
        "comparator": {
            "requirement": "required", "original_wording": "fractures", "normalized_value": "fractures",
        },
    }
    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(planned, question, "ResearchQuestionScopeError")


def test_older_studies_wording_does_not_create_population_scope() -> None:
    question = "Do older studies report fractures?"
    sub_questions = [
        "What fracture outcomes do older studies report?",
        "How are fractures described in older studies?",
        "What evidence from older studies discusses fractures?",
    ]
    spec = {
        "outcome": {
            "requirement": "required", "original_wording": "fractures", "normalized_value": "fractures",
        },
        "population": {
            "requirement": "required", "original_wording": "older studies",
            "normalized_value": "older studies",
        },
    }
    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        planned = plan_research_question(question)

    assert_deterministic_fallback(planned, question, "ResearchQuestionScopeError")


def test_legacy_planner_rejects_out_of_scope_subquestions() -> None:
    question = "Is vitamin D deficiency associated with increased fracture risk?"
    response = json.dumps({
        "sub_questions": [
            "Is vitamin D deficiency associated with fracture risk in adults?",
            "Does vitamin D supplementation reduce fracture risk?",
            "Do randomized trials compare vitamin D deficiency with placebo?",
        ],
    })
    with patch("src.agents.structured.generate", return_value=response):
        with pytest.raises(ResearchQuestionScopeError, match="original question's scope"):
            plan(question)


def test_explicit_study_design_is_preserved_and_normalized() -> None:
    question = "In adults, does vitamin D reduce hip fractures in a randomized controlled trial?"
    sub_questions = [
        "What role did vitamin D have in adults?",
        "How was vitamin D associated with hip fractures in adults?",
        "What fracture outcomes were reported among adults in the randomized controlled trial?",
    ]
    spec = {
        "population": {"requirement": "required", "original_wording": "adults",
                       "normalized_value": "adults"},
        "intervention": {"requirement": "required", "original_wording": "vitamin D",
                         "normalized_value": "vitamin D"},
        "outcome": {"requirement": "required", "original_wording": "hip fractures",
                    "normalized_value": "hip fractures"},
        "study_design": {"requirement": "required",
                         "original_wording": "randomized controlled trial",
                         "normalized_value": "randomized controlled trial"},
    }
    with patch(
        "src.agents.structured.generate",
        return_value=planner_output(question, spec, sub_questions),
    ):
        parsed = plan_research_question(question).research_question_spec
    assert parsed.study_design.requirement == "required"
    assert parsed.study_design.original_wording == "randomized controlled trial"


def test_placebo_comparator_does_not_imply_randomized_design() -> None:
    spec = {
        "population": {"requirement": "required", "original_wording": "older adults",
                       "normalized_value": "older adults"},
        "intervention": {"requirement": "required", "original_wording": "vitamin D",
                         "normalized_value": "vitamin D supplementation"},
        "comparator": {"requirement": "required", "original_wording": "placebo",
                       "normalized_value": "placebo"},
        "outcome": {"requirement": "required", "original_wording": "hip fractures",
                    "normalized_value": "hip fracture incidence"},
        "study_design": {"requirement": "unknown"},
    }
    with patch("src.agents.structured.generate", return_value=planner_output(QUESTION, spec)):
        parsed = plan_research_question(QUESTION).research_question_spec
    assert parsed.study_design.requirement == "unknown"
    assert parsed.study_design.original_wording is None
    assert parsed.study_design.normalized_value is None


def test_omitted_facet_defaults_to_unknown() -> None:
    with patch("src.agents.structured.generate", return_value=planner_output(QUESTION, {})):
        parsed = plan_research_question(QUESTION).research_question_spec
    assert all(getattr(parsed, name).requirement == "unknown" for name in (
        "population", "intervention", "comparator", "outcome", "study_design",
    ))


def test_exact_original_question_mismatch_uses_fallback() -> None:
    with patch("src.agents.structured.generate", return_value=planner_output("Altered question?", {})):
        planned = plan_research_question(QUESTION)
    assert_deterministic_fallback(planned, QUESTION, "ResearchQuestionEchoError")


def test_invalid_structured_planner_output_uses_fallback() -> None:
    invalid = json.dumps({"sub_questions": ["Only one?"], "research_question_spec": {
        "original_question": QUESTION,
    }})
    with patch("src.agents.structured.generate", return_value=invalid) as llm:
        planned = plan_research_question(QUESTION)
    assert llm.call_count == 1
    assert_deterministic_fallback(planned, QUESTION, "LLMValidationError")


def test_provider_failure_is_propagated_without_fabricated_spec() -> None:
    with patch("src.agents.structured.generate", side_effect=LLMError("provider unavailable")):
        with pytest.raises(LLMError, match="provider unavailable"):
            plan_research_question(QUESTION)


def test_existing_subquestion_planner_still_returns_list() -> None:
    with patch(
        "src.agents.structured.generate",
        return_value=json.dumps({"sub_questions": SUB_QUESTIONS}),
    ) as llm:
        assert plan(QUESTION) == SUB_QUESTIONS
    assert "Each sub-question must remain within the original question's scope" in llm.call_args.kwargs["system"]
