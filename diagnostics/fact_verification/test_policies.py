"""Regression tests for offline policies using synthetic probabilities."""

import pytest

from diagnostics.fact_verification.policies import classify
from src.config import Settings

SETTINGS = Settings(support_threshold=0.4, refute_threshold=0.9)


def scores(entailment, neutral, contradiction):
    return {"entailment": entailment, "neutral": neutral, "contradiction": contradiction}


SUPPORT = ("support", scores(.95, .04, .01))
REFUTE = ("refute", scores(.01, .02, .97))
PAIR = frozenset(("support", "refute"))


@pytest.mark.parametrize("policy,expected", [("P0", "SUPPORTED"), ("P1", "NEI"), ("P2", "SUPPORTED"), ("P3", "NEI")])
def test_dominant_neutral(policy, expected):
    assert classify(policy, [("n", scores(.44, .54, .02))], SETTINGS).verdict == expected


@pytest.mark.parametrize("policy", ["P0", "P1", "P2", "P3"])
@pytest.mark.parametrize("passage,expected", [(SUPPORT, "SUPPORTED"), (REFUTE, "REFUTED")])
def test_strong_single_passage(policy, passage, expected):
    result = classify(policy, [passage], SETTINGS)
    assert result.verdict == expected
    assert result.scores == dict([passage])
    assert (result.supporting_ids if expected == "SUPPORTED" else result.contradictory_ids) == (passage[0],)


@pytest.mark.parametrize("policy", ["P2", "P3"])
def test_opposing_comparable_passages_keep_both_traces(policy):
    decision = classify(policy, [SUPPORT, REFUTE], SETTINGS, {PAIR: "comparable"})
    assert decision.verdict == "NEI"
    assert decision.reason == "unresolved_comparable_conflict"
    assert decision.confirmed_pairs == (("support", "refute"),)
    assert decision.supporting_ids == ("support",)
    assert decision.contradictory_ids == ("refute",)
    assert decision.scores == dict([SUPPORT, REFUTE])
    assert decision == classify(policy, [REFUTE, SUPPORT], SETTINGS, {PAIR: "comparable"})


@pytest.mark.parametrize("policy", ["P2", "P3"])
def test_non_comparable_and_unknown_evidence_are_distinct(policy):
    unknown = classify(policy, [SUPPORT, REFUTE], SETTINGS)
    separated = classify(policy, [SUPPORT, REFUTE], SETTINGS, {PAIR: "non_comparable"})
    assert unknown.verdict == separated.verdict == "REFUTED"
    assert unknown.potential_pairs == separated.non_comparable_pairs == (("support", "refute"),)
    assert unknown.reason == "potential_conflict_comparability_unknown"
    assert separated.reason == "opposing_passages_non_comparable"
    assert not unknown.confirmed_pairs and not separated.confirmed_pairs


@pytest.mark.parametrize("passages", [
    [],
    [("a", scores(.39, .44, .17)), ("b", scores(.10, .20, .70))],
    [("a", scores(.10, .80, .10)), ("b", scores(.20, .70, .10))],
])
def test_empty_weak_or_multiple_neutral_passages(passages):
    result = classify("P3", passages, SETTINGS)
    assert result.verdict == "NEI"
    assert not result.supporting_ids and not result.contradictory_ids and not result.confirmed_pairs


def test_duplicate_evidence_id_is_rejected():
    with pytest.raises(ValueError, match="unique"):
        classify("P3", [SUPPORT, SUPPORT], SETTINGS)


@pytest.mark.parametrize("pair", [
    {"entailment": .5, "neutral": .5}, scores(float("nan"), .5, .5),
    scores(.95, .05, .10), scores(-.1, .3, .8), scores("0.5", .4, .1),
])
def test_invalid_probabilities_are_rejected(pair):
    with pytest.raises(ValueError, match="Invalid NLI"):
        classify("P3", [("p", pair)], SETTINGS)


@pytest.mark.parametrize("pair,expected", [
    (scores(.4, .31, .29), "SUPPORTED"), (scores(.399, .351, .25), "NEI"),
    (scores(.05, .05, .9), "REFUTED"), (scores(.05, .051, .899), "NEI"),
    (scores(.4, .4, .2), "NEI"),
])
def test_thresholds_are_inclusive_but_neutral_ties_abstain(pair, expected):
    assert classify("P3", [("p", pair)], SETTINGS).verdict == expected
