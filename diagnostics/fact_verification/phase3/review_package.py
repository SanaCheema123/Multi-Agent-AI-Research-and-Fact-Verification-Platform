"""Validate candidate structure, build a blind packet and screen source overlap."""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(name, data):
    with (HERE / name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prepare(cases):
    ids = [case["id"] for case in cases]
    passages = [item["id"] for case in cases for item in case["evidence"]]
    texts = [normalize(case["claim"]) for case in cases]
    if len(set(ids)) != len(ids) or len(set(passages)) != len(passages) or len(set(texts)) != len(texts):
        raise ValueError("Candidate IDs, passage IDs and normalized claims must be unique.")
    packet = []
    for case in cases:
        evidence_ids = [item["id"] for item in case["evidence"]]
        pairs = [sorted((left, right)) for i, left in enumerate(evidence_ids) for right in evidence_ids[i + 1:]]
        if case["human_review_status"] != "awaiting_review":
            raise ValueError("Candidate review status is inconsistent.")
        packet.append({
            "id": case["id"], "claim": case["claim"],
            "evidence": [{key: item[key] for key in ("id", "text")} for item in case["evidence"]],
            **{role: {
                "reviewer_id": None, "overall_verdict": None, "overall_rationale": None,
                "claim_scope": {},
                "passages": {key: {"verdict": None, "rationale": None, "scope": {}, "spans": []}
                             for key in evidence_ids},
                "comparability": [{"evidence_ids": pair, "relation": None, "rationale": None} for pair in pairs],
            } for role in ("reviewer_1", "reviewer_2", "adjudicator")},
        })
    return packet


def duplicate_screen(cases):
    from sentence_transformers import SentenceTransformer

    root = HERE.parents[2]
    references = {"phase2": [
        (case["id"], case["claim"]) for case in read(HERE.parent / "challenge.json")["cases"]
    ]}
    for split in ("train", "dev", "test"):
        path = root / "data" / "scifact" / "data" / f"claims_{split}.jsonl"
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        references[f"scifact_{split}"] = [(str(row["id"]), row["claim"]) for row in rows]
    model = SentenceTransformer("BAAI/bge-m3", device="cpu", local_files_only=True)
    model.max_seq_length = 256
    queries = [case["claim"] for case in cases]
    vectors = model.encode(queries, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    normalized = {normalize(text) for text in queries}
    output = {}
    for source, rows in references.items():
        embedded = model.encode([text for _, text in rows], batch_size=8,
                                normalize_embeddings=True, show_progress_bar=False)
        similarities = vectors @ embedded.T
        nearest = similarities.argmax(axis=1)
        matches = [
            {"case_id": case["id"], "nearest_reference_id": rows[int(j)][0],
             "cosine": float(similarities[i, j])}
            for i, (case, j) in enumerate(zip(cases, nearest, strict=True))
        ]
        output[source] = {
            "reference_count": len(rows),
            "exact_matches": sorted({key for key, text in rows if normalize(text) in normalized}),
            "at_or_above_review_threshold": sum(item["cosine"] >= .85 for item in matches),
            "max_cosine": max(item["cosine"] for item in matches), "nearest": matches,
        }
        print(f"Screened {source} ({len(rows)} claims).", flush=True)
    return {
        "method": "Cached BGE-M3, normalized cosine, claim text only. 0.85 is a review trigger, not a duplicate label.",
        "status": "nearest-neighbor screening only; human duplicate adjudication pending",
        "sources": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-screen", action="store_true")
    args = parser.parse_args()
    cases = read(HERE / "candidate_validation.json")["cases"]
    packet = prepare(cases)
    if args.semantic_screen:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        write("duplicate_screen.json", duplicate_screen(cases))
    else:
        write("blind_review.json", {"status": "awaiting_review", "cases": packet})
        print(f"Prepared {len(cases)} blind cases with provisional distribution "
              f"{dict(Counter(case['proposed_verdict'] for case in cases))}.")


if __name__ == "__main__":
    main()
