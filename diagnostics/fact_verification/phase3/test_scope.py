"""Isolated tests for Phase 3 scope and abstention behavior."""

from types import SimpleNamespace
import json
from pathlib import Path

import pytest

from diagnostics.fact_verification.phase3.run_experiments import reviewed_cases
from diagnostics.fact_verification.phase3.review_package import prepare
from diagnostics.fact_verification.phase3.scope import (
    Field, assess_scope, automatic_assessment, compare_scopes, gated_decision,
)
from src.config import Settings

SETTINGS = Settings(support_threshold=.4, refute_threshold=.9)
SUPPORT = ("s", {"entailment": .95, "neutral": .04, "contradiction": .01})
REFUTE = ("r", {"entailment": .01, "neutral": .02, "contradiction": .97})


def test_population_alignment_and_explicit_mismatch():
    required = {"population": "adults"}
    assert assess_scope(required, {"population": Field("adults", "adults")},
                        "The study enrolled adults.")["population"]["status"] == "aligned"
    mismatch = {"population": Field("children", "only children", incompatible_with=frozenset({"adults"}))}
    assert assess_scope(required, mismatch, "The study enrolled only children.")["population"] == {
        "status": "explicitly_incompatible", "span": "only children",
    }


def test_absent_outcome_and_compound_remain_distinct_from_unknown():
    target = {"outcome": "mobility", "required_components": "pain and mobility"}
    result = assess_scope(target, {"outcome": Field(absent=True)}, "Pain improved.")
    assert result["outcome"]["status"] == "absent"
    assert result["required_components"]["status"] == "unknown"
    assert assess_scope(target, {}, "")["outcome"]["status"] == "unknown"


def test_timeframe_mismatch_requires_grounded_span():
    required = {"timeframe": "year 2"}
    fields = {"timeframe": Field("week 2", "week 2", incompatible_with=frozenset({"year 2"}))}
    assert assess_scope(required, fields, "Follow-up at week 2.")["timeframe"]["status"] == "explicitly_incompatible"
    assert assess_scope(required, fields, "No date supplied.")["timeframe"]["status"] == "unknown"


def test_pair_comparability_separates_matching_missing_and_incompatible():
    scope = {key: Field(key, key) for key in ("population", "intervention", "comparator", "outcome", "timeframe")}
    text = "population intervention comparator outcome timeframe"
    assert compare_scopes(scope, scope, text, text) == "comparable"
    assert compare_scopes(scope, {}, text, text) == "unknown"
    other = {**scope, "timeframe": Field("week 3", "week 3", incompatible_with=frozenset({"timeframe"}))}
    assert compare_scopes(scope, other, text, "population intervention comparator outcome week 3") == "non_comparable"


def test_gate_keeps_original_scores_blocked_reason_and_order_invariance():
    pair = frozenset({"s", "r"})
    veto = {"r": "wrong outcome"}
    result, trace = gated_decision([SUPPORT, REFUTE], SETTINGS, {pair: "comparable"}, veto)
    assert (result, trace) == gated_decision([REFUTE, SUPPORT], SETTINGS, {pair: "comparable"}, veto)
    assert result.verdict == "SUPPORTED" and result.supporting_ids == ("s",)
    assert trace["original_scores"] == dict([SUPPORT, REFUTE])
    assert trace["before_gate_reason"] == "unresolved_comparable_conflict"
    assert trace["blocked_evidence"] == veto
    assert gated_decision([SUPPORT, REFUTE], SETTINGS, {pair: "non_comparable"}, {})[0].verdict == "REFUTED"


def test_gate_empty_and_invalid_probability_inputs():
    assert gated_decision([], SETTINGS, {}, {})[0].verdict == "NEI"
    with pytest.raises(ValueError, match="Invalid NLI"):
        gated_decision([("bad", {"entailment": 1.0})], SETTINGS, {}, {"bad": "veto"})


def test_automatic_probe_does_not_invent_scope():
    def score(claim, evidence, **kwargs):
        assert "leaves unresolved" in claim
        return SimpleNamespace(probabilities=SUPPORT[1])

    result = automatic_assessment("A claim.", "p", "A passage.", SETTINGS, score)
    assert result["adequacy"] == "unresolved_probe"
    assert all(field["status"] == "unknown" and field["span"] is None for field in result["facets"].values())


def test_review_gate_rejects_unreviewed_packet():
    with pytest.raises(ValueError, match="pending genuine human review"):
        reviewed_cases({"status": "awaiting_review"})


def test_candidate_packet_is_blind_and_has_unique_ids():
    directory = Path(__file__).resolve().parent
    candidates = json.loads((directory / "candidate_validation.json").read_text(encoding="utf-8"))["cases"]
    blind = json.loads((directory / "blind_review.json").read_text(encoding="utf-8"))["cases"]
    assert len(blind) == 120 and blind == prepare(candidates)
    assert all(case["reviewer_1"]["overall_verdict"] is None for case in blind)
    assert all(set(item) == {"id", "text"} for case in blind for item in case["evidence"])
