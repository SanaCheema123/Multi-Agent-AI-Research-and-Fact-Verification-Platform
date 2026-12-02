"""Run from the repo root with python -m scripts.try_retrieval."""

import argparse

from src.config import load_settings
from src.retrieval.search import rerank, search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claim", help="Claim to look up in SciFact.")
    parser.add_argument("--no-rerank", action="store_true", help="Use FAISS ranking only.")
    args = parser.parse_args()

    settings = load_settings()
    if args.no_rerank:
        settings = settings.model_copy(update={"use_reranker": False})
    candidates = search(args.claim, settings=settings)
    for rank, item in enumerate(rerank(args.claim, candidates, settings=settings), start=1):
        score = item["rerank_score"]
        rerank_score = f"{score:.4f}" if score is not None else "n/a"
        print(
            f"{rank}. {item['title']} | doc_id={item['doc_id']} "
            f"| chunk_id={item['chunk_id']} | sent_start={item['sent_start']} "
            f"| retrieval={item['retrieval_score']:.4f} | rerank={rerank_score}"
        )


if __name__ == "__main__":
    main()
