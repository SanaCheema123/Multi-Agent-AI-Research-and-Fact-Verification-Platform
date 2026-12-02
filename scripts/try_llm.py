"""Run the Stage 4 demo or measure first-response JSON validity."""

import argparse
import json
import sys

from src.agents.claim_extractor import extract_claims
from src.agents.drafter import draft_answer
from src.agents.planner import plan
from src.agents.structured import LLMValidationError
from src.config import load_settings
from src.pipeline import EVIDENCE_LIMIT
from src.retrieval.search import EvidenceDict, rerank, search

SAMPLE_QUESTION = "Does vitamin D supplementation reduce fracture risk?"
QUESTIONS = (
    SAMPLE_QUESTION,
    "How does aerobic exercise affect blood pressure?",
    "Does dietary fiber improve glycemic control in type 2 diabetes?",
    "How does sleep deprivation affect cognitive performance?",
    "What factors influence adherence to physical rehabilitation?",
)
PASSAGES = (
    "In a randomized trial, vitamin D supplementation did not reduce fractures in healthy adults.",
    "Aerobic exercise reduced systolic blood pressure in hypertensive adults over 12 weeks.",
    "Participants with type 2 diabetes consumed dietary fiber. Their glycated hemoglobin levels declined.",
    "Sleep deprivation reduced attention and slowed reaction times in the study participants.",
    "Travel time was associated with lower attendance at physical rehabilitation appointments.",
)


def measure_json_validity() -> None:
    """Run ten live prompts and count valid first responses before any repair."""
    tasks = (
        [(f"planner_{index}", plan, question) for index, question in enumerate(QUESTIONS, 1)]
        + [
            (f"extractor_{index}", _extract_first_response, passage)
            for index, passage in enumerate(PASSAGES, 1)
        ]
    )
    valid = 0
    for name, run, prompt in tasks:
        try:
            run(prompt)
        except LLMValidationError as error:
            print(f"{name} invalid ({error})")
        else:
            valid += 1
            print(f"{name} valid")
    print(f"First-response JSON and schema validity: {valid}/{len(tasks)} ({valid / len(tasks):.0%})")


def _extract_first_response(text: str) -> list[str]:
    return extract_claims(text, repair=False).claims


def demo(question: str) -> None:
    settings = load_settings()
    sub_questions = plan(question)
    print("Sub-questions")
    for sub_question in sub_questions:
        print(f"- {sub_question}")

    evidence: dict[int, EvidenceDict] = {}
    for sub_question in sub_questions:
        candidates = search(sub_question, k=settings.retrieval_pool_size, settings=settings)
        for item in rerank(sub_question, candidates, top_n=EVIDENCE_LIMIT, settings=settings):
            evidence.setdefault(item["chunk_id"], item)
    chunks = list(evidence.values())
    print(f"Retrieved evidence ({len(chunks)} unique chunks)")
    for item in chunks:
        print(f"[{item['chunk_id']}] {item['title']} (doc {item['doc_id']})")
        print(item["text"])

    draft = draft_answer(question, chunks)
    print("Draft")
    if draft.answer is None:
        print(f"{draft.status}: {draft.reason}")
        extraction = extract_claims(evidence_chunks=chunks)
    else:
        print(draft.answer)
        extraction = extract_claims(draft.answer)
    print("Extracted claims")
    if extraction.status == "no_claims":
        print("no_claims: No extractable claims were found.")
    if extraction.warning:
        print(f"Warning: {extraction.warning}")
        for item in extraction.rejected_claims:
            print(f"Claim[{item.index}] ({item.reason}): {item.preview!r}")
    print(json.dumps(extraction.claims, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=SAMPLE_QUESTION)
    parser.add_argument("--measure-json", action="store_true", help="Run ten live JSON validation prompts.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.measure_json:
        measure_json_validity()
    else:
        demo(args.question)


if __name__ == "__main__":
    main()
