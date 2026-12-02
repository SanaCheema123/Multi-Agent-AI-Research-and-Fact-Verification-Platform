"""Evaluate retrieval on gold-evidence SciFact dev claims."""

import argparse
import json

from eval.prepare_nli_eval import load_jsonl
from src.config import Settings, load_settings
from src.retrieval.search import EvidenceDict, rerank, search

DOCUMENT_CUTOFFS = (5, 10, 20)
CHUNK_POOL_SIZE = 100


def first_gold_rank(candidates: list[EvidenceDict], gold_ids: set[int]) -> int | None:
    """Return the first relevant document rank after deduplicating chunks."""
    doc_ids = dict.fromkeys(item["doc_id"] for item in candidates)
    return next((rank for rank, doc_id in enumerate(doc_ids, 1) if doc_id in gold_ids), None)


def evaluate(settings: Settings, limit: int | None = None) -> dict[str, object]:
    if limit is not None and limit < 1:
        raise ValueError("The evaluation limit must be at least 1.")
    claims = load_jsonl(settings.scifact_data_dir / "claims_dev.jsonl")
    gold_claims = [
        (row["claim"], {int(doc_id) for doc_id, annotations in row["evidence"].items() if annotations})
        for row in claims
        if any(row["evidence"].values())
    ]
    selected = gold_claims[:limit]
    if not selected:
        raise ValueError("No SciFact dev claims with gold evidence are available.")

    hit_counts = dict.fromkeys(DOCUMENT_CUTOFFS, 0)
    reciprocal_rank_sum = 0.0
    fewer_than_20_docs = 0
    for claim, gold_ids in selected:
        candidates = search(claim, k=CHUNK_POOL_SIZE, settings=settings)
        ranked = rerank(claim, candidates, top_n=len(candidates), settings=settings)
        fewer_than_20_docs += len({item["doc_id"] for item in ranked}) < max(DOCUMENT_CUTOFFS)
        rank = first_gold_rank(ranked, gold_ids)
        if rank is not None:
            reciprocal_rank_sum += 1 / rank
            for cutoff in DOCUMENT_CUTOFFS:
                hit_counts[cutoff] += rank <= cutoff

    evaluated = len(selected)
    return {
        "split": "dev",
        "ranking_unit": "document",
        "chunk_pool_size": CHUNK_POOL_SIZE,
        "mrr_scope": "All unique documents in the ranked chunk pool",
        "embedding_model": settings.embedding_model_name,
        "reranker_enabled": settings.use_reranker,
        "reranker_model": settings.reranker_model_name if settings.use_reranker else None,
        "total_dev_claims": len(claims),
        "claims_without_gold": len(claims) - len(gold_claims),
        "eligible_claims": len(gold_claims),
        "evaluated_claims": evaluated,
        "claims_with_fewer_than_20_retrieved_docs": fewer_than_20_docs,
        "hit_counts": {f"@{cutoff}": hit_counts[cutoff] for cutoff in DOCUMENT_CUTOFFS},
        **{f"recall@{cutoff}": hit_counts[cutoff] / evaluated for cutoff in DOCUMENT_CUTOFFS},
        "mrr": reciprocal_rank_sum / evaluated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Evaluate the first N eligible dev claims.")
    parser.add_argument("--no-rerank", action="store_true", help="Use FAISS ranking only.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    settings = load_settings()
    if args.no_rerank:
        settings = settings.model_copy(update={"use_reranker": False})
    metrics = evaluate(settings, args.limit)
    output = settings.results_dir / "retrieval_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Saved retrieval metrics to {output}")


if __name__ == "__main__":
    main()
