"""Offline package integrity and input validation. Does not load a model."""

from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = {
    "README.md", "requirements.txt", "run_evaluation.py", "verify_package.py",
    "assembly.py", "scope.py", "production_nli.py", "metrics.py", "config.json",
    "data/thresholds.json", "data/challenge.json", "data/comparability.json",
    "data/source_train.json", "data/documents.json", "data/risedronate.json",
}


def read(name):
    return json.loads((ROOT / name).read_bytes())


def verify():
    manifest = read("manifest.json")
    if manifest["schema_version"] != 1 or manifest["files"].keys() != REQUIRED:
        raise ValueError("Unexpected package inventory.")
    for name, expected in manifest["files"].items():
        blob = (ROOT / name).read_bytes()
        if expected != {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}:
            raise ValueError(f"Content does not match manifest: {name}")
    config, thresholds = read("config.json"), read("data/thresholds.json")
    if (thresholds["split"], thresholds["nli_model_name"],
        thresholds["support_threshold"], thresholds["refute_threshold"]) != (
        "train", config["model"], .4, .9
    ):
        raise ValueError("Unexpected production profile.")
    dev, train, docs = read("data/challenge.json")["cases"], read("data/source_train.json"), read("data/documents.json")
    case_ids = {row["id"] for row in dev}
    refs = read("data/comparability.json")["pairs"]
    if (len(dev) != 60 or len(case_ids) != 60 or len(train) != 30
            or Counter(row["label"] for row in train) != {"entailment": 10, "neutral": 10, "contradiction": 10}
            or len(refs) != 6 or any(row["case_id"] not in case_ids for row in refs)):
        raise ValueError("Evaluation counts or reference links differ.")
    r = read("data/risedronate.json")
    if [row["chunk_id"] for row in r["chunks"]] != [12263, 12264]:
        raise ValueError("Unexpected regression chunk IDs.")
    for row in train + r["chunks"]:
        sentences = docs[str(row["doc_id"])]["sentences"]
        if not row["sentence_indices"] or any(not 0 <= i < len(sentences) for i in row["sentence_indices"]):
            raise ValueError("Source sentence indices are out of range.")
    source = docs["19878070"]["sentences"][8].strip()
    if source != r["citation_hypothesis"] or any(8 not in row["sentence_indices"]
            or row["doc_id"] != 19878070 or source not in row["text"] for row in r["chunks"]):
        raise ValueError("Shared source sentence or regression hypothesis differs.")
    if set(docs) != {str(row["doc_id"]) for row in train + r["chunks"]}:
        raise ValueError("Unexpected corpus data.")
    from assembly import assemble
    from metrics import summarize
    from production_nli import MAX_PAIR_TOKENS, label_indices
    if (MAX_PAIR_TOKENS != config["max_pair_tokens"] or label_indices(config["id2label"]) !=
            {"entailment": 0, "neutral": 1, "contradiction": 2}):
        raise ValueError("NLI token cap or label order differs.")
    if not assemble(source, 19878070, [source], [0], bool).text or summarize([[1]])[:3] != (1, 1, 1):
        raise ValueError("Package import smoke test failed.")


if __name__ == "__main__":
    verify()
    print("All 15 payload hashes, imports, 60 synthetic cases, 30 TRAIN pairs and regression provenance verified.")
