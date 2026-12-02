"""Demonstrate citation validation and cross-document conflict detection."""

import argparse
import json
import sys
from collections.abc import Sequence

from pydantic import BaseModel

from src.agents.claim_extractor import extract_claims
from src.agents.drafter import draft_answer
from src.citation.validator import validate_draft
from src.config import REPO_ROOT, Settings, load_settings
from src.pipeline import EVIDENCE_LIMIT, VERDICT_LABEL, verify_one_claim
from src.retrieval.search import rerank, search
from src.schemas import ClaimResult, Evidence
from src.verification.contradiction import detect_conflicts
from src.verification.nli import verify_claim


def print_records(label: str, records: Sequence[BaseModel]) -> None:
    print(f"{label} ({len(records)})")
    print(json.dumps([record.model_dump() for record in records], indent=2, ensure_ascii=False))


def synthetic_claims(settings: Settings) -> list[ClaimResult]:
    path = REPO_ROOT / "tests" / "fixtures" / "synthetic_conflict.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    print(fixture["label"])
    results = []
    for item in fixture["claims"]:
        claim = item["claim"]
        evidence = Evidence(
            evidence_id=f"synthetic_{item['chunk_id']}",
            chunk_id=item["chunk_id"], doc_id=item["doc_id"], title="Synthetic test source",
            sent_start=0, text=claim, retrieval_score=0.0,
        )
        verdict, scores = verify_claim(claim, [evidence], settings=settings)
        results.append(ClaimResult(
            claim_id=evidence.evidence_id,
            claim_text=claim,
            evidence=[evidence],
            verdict=verdict,
            nli_scores=scores,
            confidence=scores[evidence.evidence_id][VERDICT_LABEL[verdict]],
            nli_model_name=settings.nli_model_name,
        ))
    return results


def live_demo(question: str, settings: Settings, max_claims: int) -> list[ClaimResult]:
    candidates = search(question, k=settings.retrieval_pool_size, settings=settings)
    chunks = rerank(question, candidates, top_n=EVIDENCE_LIMIT, settings=settings)
    draft = draft_answer(question, chunks)
    if draft.answer is None:
        print(f"{draft.status}: {draft.reason}")
        print_records("Citation checks", [])
        extraction = extract_claims(evidence_chunks=chunks)
    else:
        print(draft.answer)
        print_records("Citation checks", validate_draft(draft.answer, chunks, settings=settings))
        extraction = extract_claims(draft.answer)
    if extraction.warning:
        print(extraction.warning)
    selected = extraction.claims[:max_claims]
    print(f"Claims selected ({len(selected)} of {extraction.accepted_count})")
    for claim in selected:
        print(claim)
    return [
        verify_one_claim(claim, claim_id=f"demo_{index}", settings=settings)
        for index, claim in enumerate(selected, 1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default="Does vitamin D supplementation reduce fracture risk?")
    parser.add_argument("--max-claims", type=int, default=3)
    parser.add_argument("--synthetic", action="store_true", help="Run only the labeled synthetic test.")
    parser.add_argument("--llm-explanation", action="store_true")
    args = parser.parse_args()
    if args.max_claims < 1:
        parser.error("--max-claims must be at least 1")
    sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    claims = synthetic_claims(settings) if args.synthetic else live_demo(args.question, settings, args.max_claims)
    conflicts = detect_conflicts(claims, settings=settings, use_llm_explanation=args.llm_explanation)
    print_records("Potential conflicts", conflicts)


if __name__ == "__main__":
    main()
