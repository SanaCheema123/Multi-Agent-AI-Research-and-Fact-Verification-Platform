
"""Inspect local SciFact claims and evidence."""

import json
from collections import Counter
from pathlib import Path
from typing import Any


DATA_DIR = Path("data/scifact/data")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records."""
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def main() -> None:
    train = load_jsonl(DATA_DIR / "claims_train.jsonl")
    dev = load_jsonl(DATA_DIR / "claims_dev.jsonl")
    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")

    print("=" * 55)
    print("SCIFACT DATASET INSPECTION")
    print("=" * 55)

    print(f"Training claims: {len(train)}")
    print(f"Validation claims: {len(dev)}")
    print(f"Corpus documents: {len(corpus)}")

    print("\nSAMPLE CLAIM")
    sample = dev[0]

    print("Claim ID:", sample["id"])
    print("Claim:", sample["claim"])
    print("Evidence:", sample.get("evidence", {}))

    print("\nSAMPLE CORPUS DOCUMENT")
    doc = corpus[0]

    print("Document ID:", doc["doc_id"])
    print("Title:", doc["title"])
    print("Abstract sentences:", len(doc["abstract"]))

    print("\nVALIDATION EVIDENCE LABELS")

    counts: Counter[str] = Counter()
    claims_with_evidence = 0
    claims_without_evidence = 0

    for claim in dev:
        evidence = claim.get("evidence", {})

        if not evidence:
            claims_without_evidence += 1
            continue

        claims_with_evidence += 1

        for annotations in evidence.values():
            for annotation in annotations:
                counts[annotation["label"]] += 1

    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")

    print("\nClaims with evidence:", claims_with_evidence)
    print("Claims without evidence:", claims_without_evidence)

    print("\nINSPECTION COMPLETE")


if __name__ == "__main__":
    main()
