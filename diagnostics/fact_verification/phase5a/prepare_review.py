"""Build review queues and provenance records without assigning labels."""

import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from diagnostics.fact_verification.phase4.prepare_dataset import annotated_sets, norm, read_jsonl, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE4 = HERE.parent / "phase4"
PREPARED = PHASE4 / "prepared"
DATA = ROOT / "data/scifact/data"
SIGNALS = {
    "outcome_or_uncertainty": r"\b(?:outcome|uncertain|inconclusive|underpowered|non.significant|not significant)\b",
    "population_or_subgroup": r"\b(?:patients?|adults?|children|cohort|subgroup|women|men)\b",
    "timing_or_followup": r"\b(?:days?|months?|years?|weeks?|follow.up)\b",
    "possible_compound_claim": r"\b(?:and|both|as well as)\b",
}


def write(name, data):
    with (HERE / name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def build_queue(rows, train, corpus, split_ids):
    queue = []
    for row in rows:
        claim_id, doc_id, coords = row["claim_id"], row["doc_id"], row["sentence_indices"]
        claim, doc = train[claim_id], corpus[doc_id]
        assert row["label"] is None and row["status"] == "awaiting_review"
        assert claim["claim"] == row["hypothesis"] and all(0 <= i < len(doc["abstract"]) for i in coords)
        assert norm(" ".join(doc["abstract"][i] for i in coords)) == norm(row["premise"])
        gold = list(annotated_sets(claim, corpus))
        source_sets = [{"doc_id": d, "sentence_indices": list(s), "annotation": label} for d, s, label in gold]
        origin = row["origin"]
        partial = origin == "subset_of_annotated_multisentence_set"
        if partial:
            assert any(d == doc_id and set(coords) < set(s) for d, s, _ in gold)
        else:
            assert origin == "lexically_retrieved_hard_candidate" and not gold
        signals = [key for key, pattern in SIGNALS.items()
                   if re.search(pattern, row["hypothesis"] if key == "possible_compound_claim"
                                else row["hypothesis"] + " " + row["premise"], flags=re.I)]
        if partial:
            signals.insert(0, "subset_of_annotated_set")
        queue.append({
            "id": f"Q-{claim_id}-{doc_id}-" + "-".join(map(str, coords)),
            "source_split": split_ids[claim_id], "claim_id": claim_id, "doc_id": doc_id,
            "claim": claim["claim"], "evidence": row["premise"], "sentence_indices": coords,
            "document_title": doc["title"], "context": doc["abstract"],
            "origin": origin, "source_annotations": source_sets, "triage_signals": signals,
            "status": "awaiting_human_review",
        })
    queue.sort(key=lambda item: (
        item["origin"] != "subset_of_annotated_multisentence_set", -len(item["triage_signals"]), item["id"],
    ))
    assert len({item["id"] for item in queue}) == len(queue)
    return [{**item, "rank": i, "batch": "initial" if i <= 80 else "later"}
            for i, item in enumerate(queue, 1)]


def overlap(train, heldout, prepared):
    buckets = defaultdict(list)
    for row in train:
        buckets[norm(row["claim"])].append(row)
    reference = sorted(buckets)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    train_vectors = vectorizer.fit_transform(reference)
    flags = []
    for split, rows in heldout.items():
        sim = (vectorizer.transform([norm(row["claim"]) for row in rows]) @ train_vectors.T).tocoo()
        grouped = defaultdict(list)
        for i, j, score in zip(sim.row, sim.col, sim.data, strict=True):
            if score >= .85:
                grouped[int(i)].append((int(j), float(score)))
        for i, matches in sorted(grouped.items()):
            row = rows[i]
            for j, score in sorted(matches, key=lambda match: (-match[1], match[0])):
                exact = reference[j] == norm(row["claim"])
                for source in buckets[reference[j]]:
                    flags.append({
                        "id": f"{split}-{row['id']}-{source['id']}", "heldout_split": split,
                        "heldout_id": row["id"], "heldout_claim": row["claim"],
                        "train_id": source["id"], "train_claim": source["claim"], "cosine": score,
                        "kind": "exact_normalized" if exact else "lexical_candidate",
                        "review_status": "deterministic_exact_match" if exact else "awaiting_human_review",
                    })
    docs, texts = {}, {}
    for split, rows in prepared.items():
        docs[split] = {row["doc_id"] for row in rows}
        texts[split] = {norm(row["premise"]) for row in rows}
    return {
        "method": "Exact normalization and character TF-IDF (3–5 grams), cosine ≥ .85 review trigger.",
        "lexical_flagged_claims": {split: len({row["heldout_id"] for row in flags if row["heldout_split"] == split})
                                   for split in heldout},
        "exact_train_ids_to_exclude_in_B": sorted({r["train_id"] for r in flags if r["kind"] == "exact_normalized"}),
        "shared_internal_doc_ids": sorted(docs["train"] & docs["validation"]),
        "shared_internal_normalized_premises": len(texts["train"] & texts["validation"]),
        "review_queue": flags,
    }


def main():
    phase4_manifest = json.loads((PREPARED / "manifest.json").read_text(encoding="utf-8"))
    assert all(sha(PREPARED / name) == digest for name, digest in phase4_manifest["output_sha256"].items())
    train = read_jsonl(DATA / "claims_train.jsonl")
    corpus = {row["doc_id"]: row for row in read_jsonl(DATA / "corpus.jsonl")}
    splits = {key: split for split, keys in phase4_manifest["assigned_claim_ids"].items() for key in keys}
    queue = build_queue(read_jsonl(PREPARED / "review_queue.jsonl"), {row["id"]: row for row in train}, corpus, splits)
    assert len(queue) == 362
    write("review_queue.json", {"method": "Partial evidence first, then transparent text-pattern triage; no labels.",
                                "origins": dict(Counter(row["origin"] for row in queue)), "items": queue})
    write("overlap_review.json", overlap(
        train, {split: read_jsonl(DATA / f"claims_{split}.jsonl") for split in ("dev", "test")},
        {split: read_jsonl(PREPARED / f"{split}.jsonl") for split in ("train", "validation")},
    ))
    prior = json.loads((PHASE4 / "preservation_and_overlap.json").read_text(encoding="utf-8"))
    frozen = {**prior["preserved_artifact_sha256"], **{
        (PHASE4.relative_to(ROOT) / key).as_posix(): digest
        for key, digest in prior["phase4_inputs_and_output_sha256"].items()
    }}
    if any(sha(ROOT / name) != digest for name, digest in frozen.items()):
        raise ValueError("A Phase 1–4 input changed before Phase 5A.")
    write("preservation.json", {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "verified_prior_sha256": frozen,
        "additional_sha256": {
            (PHASE4 / "preservation_and_overlap.json").relative_to(ROOT).as_posix(): sha(PHASE4 / "preservation_and_overlap.json"),
            **{(DATA / name).relative_to(ROOT).as_posix(): sha(DATA / name)
               for name in ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl", "claims_test.jsonl")},
        },
    })
    print(f"Prepared {len(queue)} unlabeled candidates; initial batch: 80.")


if __name__ == "__main__":
    main()
