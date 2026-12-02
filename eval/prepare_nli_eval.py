
"""Prepare reproducible SciFact NLI evaluation pairs."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


DATA_DIR = Path("data/scifact/data")
DEFAULT_OUTPUT_PATH = Path("results/scratch/nli_eval_100.csv")
SEED = 42
PER_CLASS = 50
CSV_FIELDS = [
    "claim_id",
    "claim",
    "evidence_id",
    "source_id",
    "sentence_indices",
    "evidence",
    "gold_label",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records."""
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def build_pairs(
    claims: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join claims with annotated evidence sentences."""
    doc_lookup = {
        str(doc["doc_id"]): doc
        for doc in corpus
    }

    pairs: list[dict[str, Any]] = []

    for claim in claims:
        claim_id = claim["id"]
        claim_text = claim["claim"]

        for doc_id, annotations in claim.get(
            "evidence", {}
        ).items():
            doc = doc_lookup.get(str(doc_id))

            if doc is None:
                continue

            abstract = doc["abstract"]

            for annotation_index, annotation in enumerate(
                annotations
            ):
                label = annotation["label"]

                if label not in {"SUPPORT", "CONTRADICT"}:
                    continue

                sentence_ids = annotation["sentences"]

                if not sentence_ids:
                    continue

                if any(
                    not isinstance(i, int)
                    or i < 0
                    or i >= len(abstract)
                    for i in sentence_ids
                ):
                    continue

                evidence_text = " ".join(
                    abstract[i] for i in sentence_ids
                )

                if not evidence_text.strip():
                    continue

                pairs.append({
                    "claim_id": claim_id,
                    "claim": claim_text,
                    "evidence_id": (
                        f"{claim_id}_{doc_id}_{annotation_index}"
                    ),
                    "source_id": str(doc_id),
                    "sentence_indices": json.dumps(
                        sentence_ids
                    ),
                    "evidence": evidence_text,
                    "gold_label": label,
                })

    return pairs


def write_pairs(
    output_path: Path, pairs: list[dict[str, Any]], *, overwrite: bool = False
) -> None:
    """Write pairs without replacing an existing file unless explicitly allowed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with output_path.open(mode, newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"CSV output path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output file if it already exists.",
    )
    args = parser.parse_args()

    claims = load_jsonl(
        DATA_DIR / "claims_dev.jsonl"
    )
    corpus = load_jsonl(
        DATA_DIR / "corpus.jsonl"
    )

    pairs = build_pairs(claims, corpus)

    # Avoid repeated claim IDs in the evaluation set.
    # This reduces correlation between evaluation examples.
    by_label: dict[str, list[dict[str, Any]]] = {
        "SUPPORT": [],
        "CONTRADICT": [],
    }

    used_claims: set[str] = set()

    rng = random.Random(SEED)
    rng.shuffle(pairs)

    for pair in pairs:
        label = pair["gold_label"]
        claim_id = str(pair["claim_id"])

        if claim_id in used_claims:
            continue

        if len(by_label[label]) >= PER_CLASS:
            continue

        by_label[label].append(pair)
        used_claims.add(claim_id)

    for label, examples in by_label.items():
        if len(examples) < PER_CLASS:
            raise ValueError(
                f"Insufficient unique {label} claims: "
                f"{len(examples)} found, {PER_CLASS} needed"
            )

    selected = (
        by_label["SUPPORT"]
        + by_label["CONTRADICT"]
    )

    rng.shuffle(selected)

    try:
        write_pairs(args.output, selected, overwrite=args.overwrite)
    except FileExistsError:
        parser.error(f"Output already exists: {args.output}. Use --overwrite to replace it.")

    print("=" * 55)
    print("SCIFACT NLI EVALUATION SET")
    print("=" * 55)
    print("Total candidate pairs:", len(pairs))
    print("Selected examples:", len(selected))
    print("Unique claims:", len(used_claims))
    print("Label distribution:", dict(Counter(
        row["gold_label"] for row in selected
    )))
    print("Random seed:", SEED)
    print("Saved:", args.output)
    print("PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
