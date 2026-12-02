"""Conservative scope checks and a zero-shot adequacy probe for offline experiments."""

from dataclasses import dataclass

from diagnostics.fact_verification.policies import classify

DIMENSIONS = ("population", "intervention", "comparator", "outcome", "timeframe")
FACETS = (*DIMENSIONS, "polarity", "required_components")


@dataclass(frozen=True)
class Field:
    value: str | None = None
    span: str | None = None
    absent: bool = False
    incompatible_with: frozenset[str] = frozenset()


def normalize(text):
    return " ".join(text.casefold().split())


def grounded(field, text):
    return bool(field and field.value and field.span and normalize(field.span) in normalize(text))


def assess_scope(required, observed, passage_text):
    """Compare supplied scope metadata and retain the recorded source spans."""
    result = {}
    for facet in FACETS:
        target, match = required.get(facet), observed.get(facet)
        status = "unknown"
        if target and match:
            if match.absent:
                status = "absent"
            elif grounded(match, passage_text):
                if normalize(match.value) == normalize(target):
                    status = "aligned"
                elif normalize(target) in {normalize(value) for value in match.incompatible_with}:
                    status = "explicitly_incompatible"
        result[facet] = {"status": status, "span": match.span if grounded(match, passage_text) else None}
    return result


def compare_scopes(left, right, left_text, right_text):
    """Compare only grounded scope. Different or missing strings alone are insufficient."""
    aligned = 0
    for facet in DIMENSIONS:
        a, b = left.get(facet), right.get(facet)
        if not grounded(a, left_text) or not grounded(b, right_text):
            continue
        if (
            normalize(a.value) in {normalize(item) for item in b.incompatible_with}
            or normalize(b.value) in {normalize(item) for item in a.incompatible_with}
        ):
            return "non_comparable"
        aligned += normalize(a.value) == normalize(b.value)
    return "comparable" if aligned == len(DIMENSIONS) else "unknown"


def automatic_assessment(claim, evidence_id, passage, settings, score_pair):
    """Probe unresolvedness without asserting ungrounded extracted scope."""
    hypothesis = f"The passage leaves unresolved whether this claim is true: [{claim}]"
    scores = score_pair(hypothesis, passage, settings=settings,
                        evidence_id=f"{evidence_id}-adequacy").probabilities
    # Reuse the existing stricter cutoff for an experimental abstention veto.
    veto = (scores["entailment"] >= settings.refute_threshold
            and scores["entailment"] > max(scores["neutral"], scores["contradiction"]))
    return {
        "facets": assess_scope({}, {}, passage),
        "scope_extraction": "unavailable_for_free_text",
        "adequacy": "unresolved_probe" if veto else "unknown",
        "probe_hypothesis": hypothesis,
        "probe_scores": scores,
    }


def gated_decision(passages, settings, comparability, blocked):
    """Remove only passages with explicit experimental vetoes, then apply frozen P3."""
    original = classify("P3", passages, settings, comparability)
    remaining = [pair for pair in passages if pair[0] not in blocked]
    remaining_ids = {item[0] for item in remaining}
    scopes = {pair: relation for pair, relation in (comparability or {}).items() if pair <= remaining_ids}
    after = classify("P3", remaining, settings, scopes)
    return after, {
        "original_scores": original.scores,
        "blocked_evidence": dict(sorted(blocked.items())),
        "before_gate_reason": original.reason,
    }
