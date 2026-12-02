"""Offline alternatives to the production verdict policy."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal

from src.config import Settings
from src.schemas import Verdict
from src.verification.nli import decide_verdict

Policy = Literal["P0", "P1", "P2", "P3"]
Comparability = Literal["comparable", "non_comparable"]
Passage = tuple[str, Mapping[str, float]]
LABELS = {"entailment", "neutral", "contradiction"}


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reason: str
    supporting_ids: tuple[str, ...]
    contradictory_ids: tuple[str, ...]
    confirmed_pairs: tuple[tuple[str, str], ...]
    potential_pairs: tuple[tuple[str, str], ...]
    non_comparable_pairs: tuple[tuple[str, str], ...]
    scores: dict[str, dict[str, float]]


def _checked_scores(passages: Sequence[Passage]) -> dict[str, dict[str, float]]:
    scores = {}
    for evidence_id, pair in passages:
        if not evidence_id or evidence_id in scores:
            raise ValueError("Evidence IDs must be nonempty and unique.")
        if pair.keys() != LABELS or any(
            type(value) not in (int, float) or not 0 <= value <= 1 for value in pair.values()
        ) or not math.isclose(sum(pair.values()), 1.0, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Invalid NLI probability distribution for {evidence_id}.")
        scores[evidence_id] = dict(pair)
    return dict(sorted(scores.items()))


def _neutral_aware(pair: Mapping[str, float], settings: Settings) -> Verdict:
    entailment, neutral, contradiction = (pair[label] for label in ("entailment", "neutral", "contradiction"))
    if entailment >= settings.support_threshold and entailment > max(neutral, contradiction):
        return "SUPPORTED"
    if contradiction >= settings.refute_threshold and contradiction > max(neutral, entailment):
        return "REFUTED"
    return "NEI"


def classify(
    policy: Policy,
    passages: Sequence[Passage],
    settings: Settings,
    comparability: Mapping[frozenset[str], Comparability] | None = None,
) -> Decision:
    """Use only evidence IDs, probabilities, cutoffs and optional scope judgments."""
    if policy not in {"P0", "P1", "P2", "P3"}:
        raise ValueError(f"Unknown policy {policy}.")
    scores = _checked_scores(passages)
    scope = comparability or {}
    if any(
        len(key) != 2 or not key <= scores.keys() or value not in {"comparable", "non_comparable"}
        for key, value in scope.items()
    ):
        raise ValueError("Invalid passage comparability annotation.")
    use_neutral = policy in {"P1", "P3"}
    eligibility = {
        evidence_id: (
            _neutral_aware(pair, settings) if use_neutral
            else decide_verdict({evidence_id: pair}, settings)
        )
        for evidence_id, pair in scores.items()
    }
    supporting = tuple(evidence_id for evidence_id, label in eligibility.items() if label == "SUPPORTED")
    contradicting = tuple(evidence_id for evidence_id, label in eligibility.items() if label == "REFUTED")

    verdict = decide_verdict(scores, settings)
    reason = "baseline_pooling" if scores else "no_evidence"
    if use_neutral and scores:
        support = max((scores[key]["entailment"] for key in supporting), default=-1.0)
        refute = max((scores[key]["contradiction"] for key in contradicting), default=-1.0)
        verdict = "NEI" if support == refute == -1.0 else "SUPPORTED" if support > refute else "REFUTED"
        reason = "neutral_aware_pooling" if verdict != "NEI" else "no_eligible_passage"

    confirmed, potential, incompatible = [], [], []
    if policy in {"P2", "P3"}:
        for pair_ids in product(supporting, contradicting):
            relation = scope.get(frozenset(pair_ids))
            if relation == "comparable":
                confirmed.append(pair_ids)
            elif relation == "non_comparable":
                incompatible.append(pair_ids)
            else:
                potential.append(pair_ids)
        if confirmed:
            verdict, reason = "NEI", "unresolved_comparable_conflict"
        elif potential:
            reason = "potential_conflict_comparability_unknown"
        elif incompatible:
            reason = "opposing_passages_non_comparable"
    return Decision(
        verdict, reason, supporting, contradicting,
        tuple(confirmed), tuple(potential), tuple(incompatible), scores,
    )
