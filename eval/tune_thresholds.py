"""Tune three-class NLI thresholds on SciFact TRAIN claims."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from sklearn.metrics import f1_score

from eval.prepare_nli_eval import load_jsonl
from eval.scifact import VERDICTS, SciFactClaim, class_counts, load_claims, sample_claims
from src.config import Settings, load_settings
from src.pipeline import EVIDENCE_LIMIT, verify_one_claim
from src.schemas import Verdict
from src.verification.nli import decide_verdict, require_zero_shot, score_pair

GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def excluded_claim_ids(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if "claim_id" not in (reader.fieldnames or ()):
            raise ValueError(f"Missing claim_id column in {path}.")
        ids = {(row["claim_id"] or "").strip() for row in reader}
    if not ids or "" in ids:
        raise ValueError(f"Gold NLI CSV has missing claim IDs. Cannot safely tune using {path}.")
    return ids


def gold_scores(
    claim: SciFactClaim, corpus: dict[int, list[str]], settings: Settings
) -> dict[str, dict[str, float]]:
    scores = {}
    for doc_id, annotations in claim.evidence.items():
        if doc_id not in corpus:
            raise ValueError(f"Gold evidence document {doc_id} missing for claim {claim.claim_id}.")
        abstract = corpus[doc_id]
        for index, sentences in enumerate(annotations):
            if any(type(i) is not int or not 0 <= i < len(abstract) for i in sentences):
                raise ValueError(f"Invalid sentence indices for claim {claim.claim_id}, document {doc_id}.")
            evidence_id = f"{claim.claim_id}_{doc_id}_{index}"
            text = " ".join(abstract[i] for i in sorted(sentences))
            scores[evidence_id] = score_pair(
                claim.text, text, settings=settings, evidence_id=evidence_id
            ).probabilities
    return scores


def tune_grid(
    scored: list[tuple[Verdict, dict[str, dict[str, float]]]],
    settings: Settings,
    grid: tuple[float, ...] = GRID,
) -> tuple[float, float, float]:
    """Maximize macro-F1, breaking ties by higher support then higher refute threshold."""
    gold = [label for label, _ in scored]
    if set(gold) != set(VERDICTS):
        raise ValueError("Threshold tuning requires at least one training claim from each class.")
    candidates = []
    for support, refute in product(grid, repeat=2):
        candidate = settings.model_copy(update={"support_threshold": support, "refute_threshold": refute})
        predictions = [decide_verdict(scores, candidate) for _, scores in scored]
        macro_f1 = f1_score(gold, predictions, labels=VERDICTS, average="macro", zero_division=0)
        candidates.append((float(macro_f1), support, refute))
    score, support, refute = max(candidates)
    return support, refute, score


def tune(settings: Settings, limit: int | None, seed: int, retrieved: bool) -> dict[str, object]:
    require_zero_shot(settings)
    excluded_ids = excluded_claim_ids(settings.nli_eval_path)
    train = load_claims(settings.scifact_data_dir, "train")
    eligible = [claim for claim in train if claim.claim_id not in excluded_ids]
    selected = sample_claims(eligible, limit, seed)
    counts = class_counts(selected)
    if not all(counts.values()):
        raise ValueError(f"Threshold tuning needs all three classes. Sample counts: {counts}.")

    corpus = {}
    if not retrieved:
        corpus = {
            int(row["doc_id"]): row["abstract"]
            for row in load_jsonl(settings.scifact_data_dir / "corpus.jsonl")
        }
    scored = []
    for claim in selected:
        if retrieved:
            scores = verify_one_claim(claim.text, claim.claim_id, settings=settings).nli_scores
        else:
            scores = gold_scores(claim, corpus, settings)
        scored.append((claim.verdict, scores))
    support, refute, macro_f1 = tune_grid(scored, settings)
    return {
        "split": "train",
        "mode": "retrieved" if retrieved else "gold_evidence",
        "nli_model_name": settings.nli_model_name,
        "seed": seed,
        "available_train_claims": len(train),
        "excluded_gold_eval_ids": len(excluded_ids),
        "excluded_train_claims": len(train) - len(eligible),
        "tuned_claims": len(selected),
        "class_counts": counts,
        "grid": GRID,
        "support_threshold": support,
        "refute_threshold": refute,
        "training_macro_f1": macro_f1,
        "retrieval_pool_size": settings.retrieval_pool_size if retrieved else None,
        "evidence_limit": EVIDENCE_LIMIT if retrieved else None,
        "reranker_model_name": settings.reranker_model_name if retrieved and settings.use_reranker else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Limit the stratified TRAIN sample.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrieved", action="store_true", help="Tune using pipeline-retrieved evidence.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 3:
        parser.error("--limit must be at least 3 to include all three classes")
    settings = load_settings()
    metrics = tune(settings, args.limit, args.seed, args.retrieved)
    output = settings.results_dir / "thresholds.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Saved TRAIN thresholds to {output}")


if __name__ == "__main__":
    main()
