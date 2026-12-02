"""Bounded, provenance-preserving evidence selection for offline experiments."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import re

from diagnostics.fact_verification.phase3.scope import compare_scopes, grounded, normalize

WORD = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")
STOPWORDS = frozenset("a an and as at by for from in of on or per the to versus vs with was were is had did over".split())


@dataclass(frozen=True, order=True)
class SentenceRef:
    doc_id: int
    index: int


@dataclass(frozen=True)
class Assembly:
    anchor: SentenceRef | None
    sentences: tuple[SentenceRef, ...]
    text: str


def terms(text: str) -> set[str]:
    return set(WORD.findall(text.casefold())) - STOPWORDS


def assemble(
    claim: str,
    doc_id: int,
    sentences: Sequence[str],
    retrieved_indices: Sequence[int],
    fits: Callable[[str], bool],
    *,
    context: bool = False,
    radius: int = 8,
    max_sentences: int = 4,
) -> Assembly:
    """Rank original sentences and add nearby sentences covering missing claim terms."""
    if radius < 0 or max_sentences < 1:
        raise ValueError("Invalid context bounds.")
    indices = sorted(set(retrieved_indices))
    if any(index < 0 or index >= len(sentences) for index in indices):
        raise ValueError("Retrieved sentence indices fall outside the source document.")

    wanted = terms(claim)
    ranked_anchors = sorted(indices, key=lambda i: (-len(wanted & terms(sentences[i])), i))
    anchor = next((i for i in ranked_anchors if sentences[i].strip() and fits(sentences[i])), None)
    if anchor is None:
        return Assembly(None, (), "")
    chosen = {anchor}
    missing = wanted - terms(sentences[anchor])
    nearby = range(max(0, anchor - radius), min(len(sentences), anchor + radius + 1))
    nearby_terms = {i: wanted & terms(sentences[i]) for i in nearby} if context else {}
    while context and missing and len(chosen) < max_sentences:
        ranked = sorted(
            (i for i, words in nearby_terms.items() if i not in chosen and missing & words),
            key=lambda i: (-len(missing & nearby_terms[i]), abs(i - anchor), i),
        )
        addition = next(
            (i for i in ranked if fits(" ".join(sentences[j] for j in sorted(chosen | {i})))),
            None,
        )
        if addition is None:
            break
        chosen.add(addition)
        missing -= nearby_terms[addition]
    refs = tuple(SentenceRef(doc_id, i) for i in sorted(chosen))
    return Assembly(SentenceRef(doc_id, anchor), refs, " ".join(sentences[ref.index] for ref in refs))


def conflict_diagnostic(left: Assembly, right: Assembly, left_scope: Mapping, right_scope: Mapping) -> str:
    """Describe opposing votes without changing the production review decision."""
    if left.anchor is not None and left.anchor == right.anchor:
        return "shared source sentence"
    a, b = left_scope.get("dosage"), right_scope.get("dosage")
    if grounded(a, left.text) and grounded(b, right.text) and (
        normalize(a.value) in {normalize(value) for value in b.incompatible_with}
        or normalize(b.value) in {normalize(value) for value in a.incompatible_with}
    ):
        return "non_comparable"
    return compare_scopes(left_scope, right_scope, left.text, right.text)
