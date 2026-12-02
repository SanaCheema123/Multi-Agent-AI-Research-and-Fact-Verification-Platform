"""Build the Phase 6 ZIP from local, allowlisted source inputs and cached model metadata."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
DIAGNOSTICS = ROOT / "diagnostics/fact_verification"
HERE = DIAGNOSTICS / "phase6"
MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "added_tokens.json", "special_tokens_map.json", "spm.model")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def payload(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def extract(path, names):
    source = path.read_text(encoding="utf-8-sig")
    pieces = {}
    for node in ast.parse(source).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            piece = ast.get_source_segment(source, node)
            if getattr(node, "decorator_list", []):
                piece = "\n".join("@" + ast.get_source_segment(source, decorator)
                                  for decorator in node.decorator_list) + "\n" + piece
            pieces[name] = piece
    return "\n\n\n".join(pieces[name] for name in names) + "\n"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Source contract changed: {old}")
    return text.replace(old, new)


def build(snapshot, destination):
    config = read(DIAGNOSTICS / "phase4/training_config.json")
    revision = config["revision"]
    snapshot = snapshot / revision
    train_cutoffs = read(ROOT / "results/thresholds.json")
    assert train_cutoffs["split"] == "train" and train_cutoffs["nli_model_name"] == config["checkpoint"] == MODEL
    mapping = read(snapshot / "config.json")["id2label"]
    assert mapping == {"0": "entailment", "1": "neutral", "2": "contradiction"}

    files = {name: (HERE / "colab" / name).read_bytes() for name in (
        "run_evaluation.py", "verify_package.py", "requirements.txt", "README.md"
    )}
    files["assembly.py"] = replace_once(
        (HERE / "assembly.py").read_text(encoding="utf-8-sig"),
        "from diagnostics.fact_verification.phase3.scope", "from scope"
    ).encode()
    files["scope.py"] = ("from dataclasses import dataclass\n\n" + extract(DIAGNOSTICS / "phase3/scope.py",
        ("DIMENSIONS", "Field", "normalize", "grounded", "compare_scopes"))).encode()
    nli = extract(ROOT / "src/verification/nli.py", (
        "MAX_PAIR_TOKENS", "LABELS", "LABEL_ALIASES", "PairScores", "label_indices", "_infer_pair", "decide_verdict"
    ))
    nli = replace_once(nli, "settings: Settings, evidence_id: str", "loaded, device, evidence_id: str")
    nli = replace_once(nli, "_load_model(settings.nli_model_name, settings.local_models_only)", "loaded")
    nli = replace_once(nli, "model(**encoded)", "model(**encoded.to(device))")
    files["production_nli.py"] = (
        "from __future__ import annotations\n"
        "import logging\nfrom collections.abc import Mapping\nfrom dataclasses import dataclass\n"
        "from math import isfinite\n\nLOGGER = logging.getLogger(__name__)\n\n"
        "def record(_name):\n    pass\n\n" + nli
    ).encode()
    files["metrics.py"] = extract(ROOT / "app/experiments.py", ("summarize",)).encode()
    files["data/thresholds.json"] = (ROOT / "results/thresholds.json").read_bytes()
    for name in ("challenge.json", "comparability.json"):
        files[f"data/{name}"] = (DIAGNOSTICS / name).read_bytes()

    source_train = DIAGNOSTICS / "phase4/prepared/validation.jsonl"
    pairs, quotas = [], Counter()
    for line in source_train.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if quotas[row["label"]] < 10:
            quotas[row["label"]] += 1
            pairs.append(row)
    assert quotas == {"entailment": 10, "contradiction": 10, "neutral": 10}
    files["data/source_train.json"] = payload(pairs)
    doc_id = 19878070
    wanted = {doc_id, *(row["doc_id"] for row in pairs)}
    corpus = ROOT / "data/scifact/data/corpus.jsonl"
    with corpus.open(encoding="utf-8") as stream:
        documents = {doc["doc_id"]: {"title": doc["title"], "sentences": doc["abstract"]}
                     for line in stream if (doc := json.loads(line))["doc_id"] in wanted}
    assert documents.keys() == wanted
    files["data/documents.json"] = payload(documents)
    chunks = read(ROOT / "data/scifact_chunks.json")
    selected = [{**chunks[i], "sentence_indices": list(range(chunks[i]["sent_start"], chunks[i]["sent_start"] + 3))}
                for i in (12263, 12264)]
    assert all(row["doc_id"] == doc_id for row in selected)
    claim_tree = ast.parse((HERE / "evaluate.py").read_text(encoding="utf-8-sig"))
    claim = next(ast.literal_eval(node.value) for node in claim_tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "CLAIM")
    files["data/risedronate.json"] = payload({
        "verification_hypothesis": claim,
        "citation_hypothesis": documents[doc_id]["sentences"][8].strip(),
        "chunks": selected,
        "reported_rounded_reference": {
            "12263": {"entailment": .033, "contradiction": .954, "citation_entailment": .971},
            "12264": {"entailment": .888, "contradiction": .085, "citation_entailment": .936},
        },
    })
    files["config.json"] = payload({
        "model": MODEL, "revision": revision, "id2label": mapping,
        "model_files_sha256": {name: sha(snapshot / name) for name in MODEL_FILES},
        "precision": "float32", "max_pair_tokens": 512, "scope_radius": 8, "max_context_sentences": 4,
        "reference_absolute_tolerance": .001, "citation_entailment_threshold": .75,
        "source_train_full_file_sha256": sha(source_train), "source_corpus_sha256": sha(corpus),
    })
    files["manifest.json"] = payload({"schema_version": 1, "files": {
        name: {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        for name, blob in sorted(files.items())
    }})
    with ZipFile(destination, "x", ZIP_DEFLATED) as archive:
        for name, blob in sorted(files.items()):
            archive.writestr(name, blob)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, default=Path.home() / ".cache/huggingface/hub" /
                        f"models--{MODEL.replace('/', '--')}/snapshots")
    parser.add_argument("--output", type=Path, default=HERE / "phase6_colab_evaluation.zip")
    args = parser.parse_args()
    build(args.snapshots, args.output)
