"""Build a TRAIN-derived scientific dataset after genuine adjudication."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from diagnostics.fact_verification.phase4.prepare_dataset import LABELS, norm, read_jsonl, sha
from diagnostics.fact_verification.phase5a.annotations import validate
from diagnostics.fact_verification.phase5a.prepare_review import HERE, PHASE4, PREPARED


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def eligible_reviews(export, queue_digest, candidates):
    if export.get("queue_sha256") != queue_digest:
        raise ValueError("Annotations refer to another queue revision.")
    grouped, seen = defaultdict(list), set()
    for row in export["annotations"]:
        validate(row, candidates.keys())
        key = (row["sample_id"], row["reviewer_id"])
        if key in seen or not row.get("updated_utc"):
            raise ValueError("Duplicate review or missing timestamp.")
        seen.add(key)
        grouped[row["sample_id"]].append(row)
    selected = {}
    for sample_id, rows in grouped.items():
        reviewers = [row for row in rows if row["role"] == "reviewer"]
        adjudications = [row for row in rows if row["role"] == "adjudicator"]
        if len(reviewers) >= 2 and len(adjudications) == 1:
            label = adjudications[0]
            if label["label"] == "NEI" and label["relevant"]:
                selected[sample_id] = {
                    "reviewer_ids": sorted(row["reviewer_id"] for row in reviewers),
                    "adjudicator_id": label["reviewer_id"],
                    "adjudication_rationale": label["rationale"], "adjudicated_utc": label["updated_utc"],
                }
    return selected


def build(base, candidates, reviews, excluded, assigned):
    out = {"train": [], "validation": []}
    seen = set()
    for split, rows in base.items():
        for row in rows:
            if row["claim_id"] not in assigned[split] or row["split"] != split:
                raise ValueError("Source claim split assignment mismatch.")
            if row["claim_id"] not in excluded and row["origin"] == "scifact_annotated_evidence_set":
                seen.add((norm(row["hypothesis"]), norm(row["premise"])))
                out[split].append(row)
    for sample_id, provenance in sorted(reviews.items()):
        item = candidates[sample_id]
        claim_id, split = item["claim_id"], item["source_split"]
        if claim_id not in assigned[split]:
            raise ValueError("Reviewed sample does not match its original claim group split.")
        key = norm(item["claim"]), norm(item["evidence"])
        if claim_id in excluded or key in seen:
            continue
        seen.add(key)
        out[split].append({
            "split": split, "claim_id": claim_id, "doc_id": item["doc_id"],
            "sentence_indices": item["sentence_indices"], "hypothesis": item["claim"],
            "premise": item["evidence"], "label": "neutral", "label_id": LABELS["neutral"],
            "origin": "human_adjudicated_relevant_neutral", "review_sample_id": sample_id,
            "review_provenance": provenance,
        })
    for field in ("claim_id", "hypothesis"):
        if ({norm(str(row[field])) for row in out["train"]} &
            {norm(str(row[field])) for row in out["validation"]}):
            raise ValueError(f"Cross-split contamination in {field}.")
    return out


def overlap_exclusions(report, reviewed):
    excluded = set(report["exact_train_ids_to_exclude_in_B"])
    candidate_ids = {row["id"]: row for row in report["review_queue"]}
    for entry in reviewed:
        match = candidate_ids.get(entry["id"])
        if (not match or entry["relation"] not in {"semantic_duplicate", "shared_topic", "different", "ambiguous"}
            or entry.get("human_attestation") is not True or not entry["reviewer_id"].strip()
            or not entry["rationale"].strip()):
            raise ValueError("Invalid human overlap decision.")
        if entry["relation"] == "semantic_duplicate":
            excluded.add(match["train_id"])
    return excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--overlap-decisions", type=Path)
    args = parser.parse_args()
    if not args.annotations:
        print("Configuration B: pending genuine adjudicated relevant NEI reviews.")
        return
    queue = HERE / "review_queue.json"
    queue_digest = hashlib.sha256(queue.read_bytes()).hexdigest()
    candidates = {row["id"]: row for row in read(queue)["items"]}
    reviews = eligible_reviews(read(args.annotations), queue_digest, candidates)
    report = read(HERE / "overlap_review.json")
    excluded = overlap_exclusions(report, read(args.overlap_decisions) if args.overlap_decisions else [])
    manifest = read(PREPARED / "manifest.json")
    base = {}
    for split in ("train", "validation"):
        path = PREPARED / f"{split}.jsonl"
        if sha(path) != manifest["output_sha256"][path.name]:
            raise ValueError("Original prepared data hash mismatch.")
        base[split] = read_jsonl(path)
    result = build(base, candidates, reviews, excluded,
                   {split: set(ids) for split, ids in manifest["assigned_claim_ids"].items()})
    if any({row["label"] for row in rows} != LABELS.keys() for rows in result.values()):
        raise ValueError("Configuration B remains pending: each original split needs adjudicated relevant NEI.")
    output = HERE / "prepared_b"
    output.mkdir(exist_ok=False)
    for split, rows in result.items():
        with (output / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "label_mapping": LABELS, "assigned_claim_ids": manifest["assigned_claim_ids"],
            "original_manifest_sha256": sha(PREPARED / "manifest.json"),
            "configuration_a_hyperparameters_sha256": sha(PHASE4 / "training_config.json"),
            "overlap_queue_sha256": sha(HERE / "overlap_review.json"),
            "overlap_decisions_sha256": sha(args.overlap_decisions) if args.overlap_decisions else None,
            "queue_sha256": queue_digest, "adjudication_export_sha256": sha(args.annotations),
            "excluded_claim_ids": sorted(excluded),
            "class_counts": {split: dict(Counter(row["label"] for row in rows)) for split, rows in result.items()},
            "output_sha256": {path.name: sha(path) for path in output.glob("*.jsonl")},
        }, stream, indent=2)
    print("Configuration B materialized. Review label balance and provenance before any training.")


if __name__ == "__main__":
    main()
