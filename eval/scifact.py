"""Load annotated SciFact splits and sample claims reproducibly."""

from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Literal

from eval.prepare_nli_eval import load_jsonl
from src.schemas import Verdict

VERDICTS: tuple[Verdict, ...] = ("SUPPORTED", "REFUTED", "NEI")
ANNOTATION_LABELS: dict[str, Verdict] = {"SUPPORT": "SUPPORTED", "CONTRADICT": "REFUTED"}


@dataclass(frozen=True)
class SciFactClaim:
    claim_id: str
    text: str
    verdict: Verdict
    evidence: dict[int, list[list[int]]]


def load_claims(data_dir: Path, split: Literal["train", "dev"]) -> list[SciFactClaim]:
    claims = []
    for row in load_jsonl(data_dir / f"claims_{split}.jsonl"):
        verdicts = set()
        evidence = {}
        for doc_id, annotations in row["evidence"].items():
            for annotation in annotations:
                label = annotation["label"]
                sentences = annotation["sentences"]
                if label not in ANNOTATION_LABELS or not sentences:
                    raise ValueError(f"Invalid gold annotation on SciFact claim {row['id']}.")
                verdicts.add(ANNOTATION_LABELS[label])
                evidence.setdefault(int(doc_id), []).append(sentences)
        if len(verdicts) > 1:
            raise ValueError(f"Mixed gold verdicts on SciFact claim {row['id']}.")
        claims.append(SciFactClaim(str(row["id"]), row["claim"], next(iter(verdicts), "NEI"), evidence))
    if not claims:
        raise ValueError(f"No claims found in SciFact {split} split.")
    return claims


def sample_claims(
    claims: list[SciFactClaim], limit: int | None, seed: int
) -> list[SciFactClaim]:
    """For a limited run, cycle through seeded class groups until the budget is reached."""
    if limit is not None and limit < 1:
        raise ValueError("Limit must be at least 1.")
    if limit is None or limit >= len(claims):
        return claims
    rng = Random(seed)
    groups = [[claim for claim in claims if claim.verdict == label] for label in VERDICTS]
    for group in groups:
        rng.shuffle(group)
    rng.shuffle(groups)

    selected = []
    while len(selected) < limit:
        for group in groups:
            if group:
                selected.append(group.pop())
            if len(selected) == limit:
                break
    return selected


def class_counts(claims: list[SciFactClaim]) -> dict[Verdict, int]:
    return {label: sum(claim.verdict == label for claim in claims) for label in VERDICTS}
