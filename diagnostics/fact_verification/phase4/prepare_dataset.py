"""Build a TRAIN-only SciFact pair dataset and a separate neutral review queue."""

import argparse
import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
ANNOTATIONS = {"SUPPORT": "entailment", "CONTRADICT": "contradiction"}
SEED = 42
NEAR = .85


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def terms(text):
    return {word for word in norm(text).split() if len(word) > 2 and word not in ENGLISH_STOP_WORDS}


def annotated_sets(row, corpus):
    for key, annotations in row["evidence"].items():
        doc_id = int(key)
        if doc_id not in corpus:
            raise ValueError(f"Unknown document {key} in claim {row['id']}.")
        abstract = corpus[doc_id]["abstract"]
        for item in annotations:
            indices = item["sentences"]
            if (item["label"] not in ANNOTATIONS or not indices or len(indices) != len(set(indices))
                or any(type(i) is not int or not 0 <= i < len(abstract) for i in indices)):
                raise ValueError(f"Invalid annotation or coordinates for claim {row['id']}, doc {key}.")
            yield doc_id, tuple(sorted(indices)), ANNOTATIONS[item["label"]]


def audit_claims(rows, corpus):
    labels, sets = Counter(), Counter()
    annotations = []
    for row in rows:
        entries = list(annotated_sets(row, corpus))
        annotations.extend((row["id"], *entry) for entry in entries)
        by_doc = defaultdict(set)
        for doc, indices, label in entries:
            by_doc[doc].add(label)
            sets["multi_sentence_sets"] += len(indices) > 1
        sets["claims_with_multiple_sets"] += len(entries) > 1
        sets["claims_with_mixed_document_labels"] += len({entry[2] for entry in entries}) > 1
        sets["documents_with_opposite_annotations_in_claim"] += sum(len(label) > 1 for label in by_doc.values())
        labels["+".join(sorted({e[2] for e in entries})) or "no_annotated_evidence"] += 1
    return {
        "claims": len(rows), "labels": dict(labels), "annotation_sets": len(annotations),
        "duplicated_annotation_sets": len(annotations) - len(set(annotations)),
        "unique_annotated_docs": len({row[1] for row in annotations}),
        "duplicate_ids": len(rows) - len({row["id"] for row in rows}),
        "duplicate_normalized_text_rows": len(rows) - len({norm(row["claim"]) for row in rows}),
        "blank_claims": sum(not norm(row["claim"]) for row in rows), **sets,
    }


def claim_groups(rows):
    """Group exact normalized claims and high-similarity TRAIN character matches."""
    texts = [norm(row["claim"]) for row in rows]
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    scores = (vectors @ vectors.T).tocoo()
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    pairs = []
    for i, j, score in zip(scores.row, scores.col, scores.data, strict=True):
        if i < j and score >= NEAR:
            parents[root(j)] = root(i)
            pairs.append({"ids": [rows[i]["id"], rows[j]["id"]], "cosine": float(score)})
    return [root(i) for i in range(len(rows))], pairs


def split_claims(rows, corpus):
    groups, neighbors = claim_groups(rows)
    labels = []
    for row in rows:
        kinds = {entry[2] for entry in annotated_sets(row, corpus)}
        labels.append("+".join(sorted(kinds)) or "neutral")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, val = next(splitter.split(rows, labels, groups))
    assert not {groups[i] for i in train} & {groups[i] for i in val}
    return {rows[i]["id"]: split for split, indices in (("train", train), ("validation", val))
            for i in indices}, neighbors


def make_pair(row, corpus, doc_id, indices, label, origin):
    premise = " ".join(corpus[doc_id]["abstract"][i].strip() for i in indices)
    if not premise.strip() or not row["claim"].strip():
        raise ValueError("Empty NLI premise or hypothesis.")
    return {
        "claim_id": row["id"], "doc_id": doc_id, "sentence_indices": list(indices),
        "premise": premise, "hypothesis": row["claim"], "label": label,
        "label_id": LABELS[label], "origin": origin,
    }


def prepare(rows, corpus):
    splits, neighbors = split_claims(rows, corpus)
    rng = random.Random(SEED)
    gold_docs = {doc for row in rows for doc, _, _ in annotated_sets(row, corpus)}
    doc_ids = sorted(corpus)
    weak_pool = [doc for doc in doc_ids if doc not in gold_docs and len(corpus[doc]["abstract"]) > 0]
    passages = [" ".join(corpus[doc]["abstract"][:3]) for doc in doc_ids]
    content = [terms(f"{corpus[doc]['title']} {text}") for doc, text in zip(doc_ids, passages, strict=True)]
    by_doc = dict(zip(doc_ids, content, strict=True))
    review, pairs, seen, used_weak = [], [], {}, set()
    duplicates = 0
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_vectors = vectorizer.fit_transform(passages)
    claim_vectors = vectorizer.transform([row["claim"] for row in rows])
    for index, row in enumerate(rows):
        gold = list(annotated_sets(row, corpus))
        own_gold_docs = {doc for doc, _, _ in gold}
        candidates = [make_pair(row, corpus, doc, coords, label, "scifact_annotated_evidence_set")
                      for doc, coords, label in gold]
        if not gold:
            claim_terms = terms(row["claim"])
            # A deliberately low-overlap weak negative, with no doc reused across these pairs.
            eligible = [doc for doc in weak_pool if doc not in used_weak and not claim_terms & by_doc[doc]]
            if eligible:
                doc = rng.choice(eligible)
                used_weak.add(doc)
                candidates.append(make_pair(row, corpus, doc, range(min(3, len(corpus[doc]["abstract"]))),
                                            "neutral", "weak_unrelated_negative"))
            # High lexical proximity sends a passage to review. This does not assign an NLI label.
            similarities = (claim_vectors[index] @ doc_vectors.T).toarray()[0]
            for j in np.argsort(-similarities, kind="stable"):
                doc = doc_ids[j]
                if similarities[j] <= 0:
                    break
                if doc not in own_gold_docs and doc not in used_weak and corpus[doc]["abstract"]:
                    review.append({
                        "claim_id": row["id"], "doc_id": doc, "hypothesis": row["claim"],
                        "premise": passages[j], "sentence_indices": list(range(min(3, len(corpus[doc]["abstract"])))),
                        "origin": "lexically_retrieved_hard_candidate", "label": None, "status": "awaiting_review",
                    })
                    break
        checked_singletons = {(doc, indices[0]) for doc, indices, _ in gold if len(indices) == 1}
        for doc, coords, _ in gold:
            if len(coords) > 1 and (doc, coords[0]) not in checked_singletons:
                review.append({
                    "claim_id": row["id"], "doc_id": doc, "hypothesis": row["claim"],
                    "premise": corpus[doc]["abstract"][coords[0]], "sentence_indices": [coords[0]],
                    "origin": "subset_of_annotated_multisentence_set", "label": None, "status": "awaiting_review",
                })
                break
        for pair in candidates:
            key = (norm(pair["hypothesis"]), norm(pair["premise"]))
            if key in seen:
                if seen[key] != pair["label"]:
                    raise ValueError("Opposite labels found for the same normalized claim–premise pair.")
                duplicates += 1
                continue
            seen[key] = pair["label"]
            pairs.append({**pair, "split": splits[row["id"]]})
    return pairs, review, splits, neighbors, duplicates


def stats(rows, tokenizer):
    from collections import Counter

    encoded = tokenizer([row["premise"] for row in rows], [row["hypothesis"] for row in rows],
                        truncation=False, verbose=False)
    lengths = [len(tokens) for tokens in encoded["input_ids"]]
    return {
        "pairs": len(rows), "classes": dict(Counter(row["label"] for row in rows)),
        "origins": dict(Counter(row["origin"] for row in rows)),
        "unique_claim_ids": len({row["claim_id"] for row in rows}),
        "unique_normalized_claim_texts": len({norm(row["hypothesis"]) for row in rows}),
        "unique_normalized_evidence": len({norm(row["premise"]) for row in rows}),
        "token_length": {"min": min(lengths), "median": float(np.median(lengths)),
                         "p95": float(np.percentile(lengths, 95)), "max": max(lengths),
                         "above_256": sum(length > 256 for length in lengths)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/scifact/data")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    paths = {name: args.data / name for name in ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl", "claims_test.jsonl")}
    corpus_rows = read_jsonl(paths["corpus.jsonl"])
    corpus = {item["doc_id"]: item for item in corpus_rows}
    train, dev, test = (read_jsonl(paths[f"claims_{name}.jsonl"]) for name in ("train", "dev", "test"))
    if len(corpus_rows) != len(corpus) or len({row["id"] for row in train}) != len(train):
        raise ValueError("Repeated corpus or TRAIN IDs.")
    pairs, review, split, lexical, duplicates = prepare(train, corpus)
    sub = {name: [row for row in pairs if row["split"] == name] for name in ("train", "validation")}
    for key in ("claim_id", "hypothesis"):
        assert not ({norm(str(row[key])) for row in sub["train"]} & {norm(str(row[key])) for row in sub["validation"]})
    tokenizer = AutoTokenizer.from_pretrained("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                                              revision="6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
                                              local_files_only=True)
    overlaps = {}
    train_text = {norm(row["claim"]) for row in train}
    train_ids = {row["id"] for row in train}
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    reference = vectorizer.fit_transform(sorted(train_text))
    for name, rows in (("dev", dev), ("test", test)):
        texts = [norm(row["claim"]) for row in rows]
        nearest = (vectorizer.transform(texts) @ reference.T).max(axis=1).toarray().ravel()
        overlaps[name] = {
            "exact_normalized_claims": len(train_text & set(texts)),
            "heldout_claim_ids_with_exact_match": [row["id"] for row, text in zip(rows, texts) if text in train_text],
            "shared_ids": len(train_ids & {row["id"] for row in rows}),
            "lexical_neighbor_at_or_above_point_85": sum(float(score) >= NEAR for score in nearest),
        }
    out = HERE / "prepared"
    out.mkdir(exist_ok=False)
    manifest = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "seed": SEED, "label_mapping": LABELS,
        "input_sha256": {name: sha(path) for name, path in paths.items()},
        "corpus": {"documents": len(corpus), "empty_titles": sum(not item["title"].strip() for item in corpus_rows),
                   "empty_abstracts": sum(not item["abstract"] for item in corpus_rows)},
        "scifact": {"train": audit_claims(train, corpus), "dev": audit_claims(dev, corpus),
                    "test": {"claims": len(test), "public_gold": False,
                             "fields": sorted({key for row in test for key in row}),
                             "duplicate_normalized_text_rows": len(test) - len({norm(row["claim"]) for row in test})}},
        "split_method": "First fold of seed-42 five-fold stratified group split, TRAIN only",
        "assigned_claim_ids": {name: sorted(key for key, value in split.items() if value == name) for name in sub},
        "internal_claim_grouping_neighbors": lexical, "heldout_text_audit": overlaps,
        "audit_method": "Normalized exact and character TF-IDF 3–5 gram cosine; no semantic duplicate adjudication",
        "train_validation_shared_docs": len({row["doc_id"] for row in sub["train"]} &
                                            {row["doc_id"] for row in sub["validation"]}),
        "dropped_normalized_duplicate_pairs": duplicates,
        "neutral_review_queue": dict(Counter(row["origin"] for row in review)),
        "tokenizer": {"model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                      "revision": "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"},
        "datasets": {name: stats(rows, tokenizer) for name, rows in {"all": pairs, **sub}.items()},
    }
    for name, rows in {**sub, "review_queue": review}.items():
        with (out / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    manifest["output_sha256"] = {path.name: sha(path) for path in out.glob("*.jsonl")}
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Prepared {len(pairs)} pairs and {len(review)} unlabeled review candidates.")


if __name__ == "__main__":
    main()
