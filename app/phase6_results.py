"""Verify and load the preserved Phase 6 GPU result export."""

import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from app.experiments import summarize

FILES = {"phase6_gpu_results.json", "run.log", "SHA256SUMS"}
METHODS = ("full", "sentence", "context", "context_dedup")
DATASETS = {"synthetic_development": 60, "source_train_pairs": 30}
LABELS = ("SUPPORTED", "REFUTED", "NEI")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_checksums(raw):
    entries = [line.split() for line in raw["SHA256SUMS"].decode("ascii").splitlines()]
    require(len(entries) == 2 and all(len(entry) == 2 for entry in entries), "Malformed SHA256SUMS.")
    require({entry[1] for entry in entries} == FILES - {"SHA256SUMS"}, "Unexpected checksum inventory.")
    for hash_value, name in entries:
        require(digest(raw[name]) == hash_value, f"Checksum mismatch: {name}.")


def classifications(rows):
    matrix = [[0] * 3 for _ in LABELS]
    for row in rows:
        matrix[LABELS.index(row["gold"])][LABELS.index(row["prediction"])] += 1
    n, accuracy, f1, classes = summarize(matrix)
    positive = [row for row in rows if row["reference_conflict"] is True]
    negative = [row for row in rows if row["reference_conflict"] is False]
    return {
        "samples": n, "accuracy": accuracy, "macro_f1": f1,
        **{f"macro_{metric}": sum(item[metric] for item in classes) / 3 for metric in ("precision", "recall")},
        "per_class": dict(zip(LABELS, classes, strict=True)), "nei_recall": classes[2]["recall"],
        "confusion_matrix": matrix, "labels_actual_rows_predicted_columns": list(LABELS),
        "false_support_rate_among_gold_non_support": (matrix[1][0] + matrix[2][0]) / (sum(matrix[1]) + sum(matrix[2])),
        "false_refutation_rate_among_gold_non_refute": (matrix[0][1] + matrix[2][1]) / (sum(matrix[0]) + sum(matrix[2])),
        "synthetic_conflict_reference_positive": len(positive),
        "synthetic_conflict_reference_negative": len(negative),
        "opposing_vote_false_conflict_rate": sum(row["opposing"] for row in negative) / len(negative) if negative else None,
        "opposing_vote_conflict_recall": sum(row["opposing"] for row in positive) / len(positive) if positive else None,
    }


def check_score(row):
    p = row["probabilities"]
    logits = row["logits"]
    require(p.keys() == logits.keys() == {"entailment", "neutral", "contradiction"}, "Wrong score labels.")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in logits.values()), "Invalid logits.")
    weights = {k: math.exp(v - max(logits.values())) for k, v in logits.items()}
    require(all(type(p[k]) in (int, float) and 0 <= p[k] <= 1
                and math.isclose(p[k], v / sum(weights.values()), abs_tol=2e-6)
                for k, v in weights.items()), "Invalid probability or softmax mismatch.")


def check_prediction(row):
    require(bool(row["evidence"]), "Missing scored evidence.")
    for item in row["evidence"]:
        check_score(item)
        require(type(item["reused"]) is bool and 0 < item["scored_tokens"] <= min(item["pair_tokens"], 512),
                "Invalid token or reuse record.")
    evidence = row["evidence"]
    support = max(item["probabilities"]["entailment"] for item in evidence)
    refute = max(item["probabilities"]["contradiction"] for item in evidence)
    predicted = "SUPPORTED" if support >= .4 and support > refute else "REFUTED" if refute >= .9 else "NEI"
    require(predicted == row["prediction"], "Saved prediction disagrees with frozen thresholds.")
    require(type(row["opposing"]) is bool and row["opposing"] == bool(row["opposing_pairs"]),
            "Inconsistent opposing-vote record.")
    require(row["reuse_count"] == sum(e["reused"] for e in evidence)
            and row["forwards"] + row["reuse_count"] == len(evidence), "Wrong forward or reuse count.")
    require(math.isfinite(row["seconds"]) and row["seconds"] >= 0, "Invalid case latency.")


def check_opposition(row, baseline):
    def vote(item, label):
        p = item["probabilities"]
        if label == "entailment":
            return p[label] >= .4 and p[label] > max(p["contradiction"], p["neutral"])
        return p[label] >= .9 and p[label] > p["entailment"]

    source = {item["id"]: item["premise"] for item in baseline["evidence"]}
    evidence = row["evidence"]
    expected = {(a["id"], b["id"]) for a in evidence for b in evidence
                if a["id"] != b["id"] and source[a["id"]] != source[b["id"]]
                and vote(a, "entailment") and vote(b, "contradiction")}
    recorded = [(pair["supported"], pair["refuted"]) for pair in row["opposing_pairs"]]
    require(len(recorded) == len(expected) and set(recorded) == expected, "Opposing votes disagree with raw scores.")


def validate_export(raw):
    check_checksums(raw)
    data = json.loads(raw["phase6_gpu_results.json"])
    log = raw["run.log"].decode("utf-8")
    require("Saved " in log, "Run log lacks completion marker.")
    config = data["config"]
    cutoffs = data["production_train_thresholds"]
    require(config["model"] == cutoffs["nli_model_name"] == "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
            and config["revision"] == "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
            and config["id2label"] == {"0": "entailment", "1": "neutral", "2": "contradiction"}
            and (cutoffs["split"], cutoffs["support_threshold"], cutoffs["refute_threshold"]) == ("train", .4, .9),
            "Unexpected model, revision, mapping or thresholds.")
    require(all(set(data[k]) == set(METHODS) for k in ("predictions", "metrics", "performance", "risedronate")),
            "Unexpected method set.")
    metrics, identities = {}, {}
    for method in METHODS:
        predictions = data["predictions"][method]
        require(predictions.keys() == DATASETS.keys(), "Unexpected dataset set.")
        metrics[method] = {}
        for dataset, count in DATASETS.items():
            rows = predictions[dataset]
            require(len(rows) == count and len({row["id"] for row in rows}) == count, "Wrong case count or duplicate ID.")
            keys = {(row["id"], row["gold"], row["hypothesis"], row["category"], row["reference_conflict"]) for row in rows}
            require(keys == identities.setdefault(dataset, keys), "Different case sets across methods.")
            baseline = {row["id"]: row for row in data["predictions"]["full"][dataset]}
            for row in rows:
                check_prediction(row)
                check_opposition(row, baseline[row["id"]])
            computed = classifications(rows)
            require(computed == data["metrics"][method][dataset], "Metrics disagree with saved predictions.")
            metrics[method][dataset] = computed
        regression = data["risedronate"][method]
        check_prediction(regression)
        check_opposition(regression, data["risedronate"]["full"])
        require([(item["id"], item["doc_id"]) for item in regression["evidence"]] ==
                [("12263", 19878070), ("12264", 19878070)], "Unexpected regression provenance.")
        rows = [*predictions["synthetic_development"], *predictions["source_train_pairs"], regression]
        performance = data["performance"][method]
        for name, field in (("forwards", "forwards"), ("reused_pairs", "reuse_count")):
            require(sum(row[field] for row in rows) == performance[name], "Aggregate inference count disagrees.")
        require(math.isclose(sum(row["seconds"] for row in rows) / len(rows),
                             performance["latency_seconds_per_case_mean"], abs_tol=1e-10), "Mean latency disagrees.")
        require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in performance.values()),
                "Invalid measurement.")
        require(f'{method}: 91 cases, {performance["forwards"]} forwards' in log, "Run log count disagrees.")
    ablations = data["ablations"]
    require(len(ablations) == len({(r["variant"], r["source_id"]) for r in ablations}) == 21, "Wrong ablation inventory.")
    for row in ablations:
        check_score(row)
    replay = data["risedronate_reference"]
    full = data["risedronate"]["full"]
    citation = {row["source_id"]: row["probabilities"]["entailment"] for row in ablations
                if row["variant"] == "citation_text"}
    require(type(replay["threshold_vote_reversal"]) is bool
            and replay["threshold_vote_reversal"] ==
            any(pair["supported"] == "12264" and pair["refuted"] == "12263" for pair in full["opposing_pairs"]),
            "Risedronate reversal record disagrees.")
    for item in full["evidence"]:
        key = item["id"]
        scores = {name: item["probabilities"][name] for name in ("entailment", "contradiction")}
        scores["citation_entailment"] = citation[key]
        for name, value in scores.items():
            check = replay["score_checks"][key][name]
            delta = value - check["reported"]
            require(value == check["actual"] and delta == check["delta"]
                    and (abs(delta) <= replay["absolute_tolerance"]) is check["within_tolerance"],
                    "Risedronate score replay disagrees.")
    return {**data, "metrics": metrics}


def import_export(source: Path, destination: Path, *, files=FILES, validator=validate_export, max_bytes=4_000_000):
    import tempfile

    archive_bytes = source.read_bytes()
    with ZipFile(source) as archive:
        members = archive.infolist()
        require(len(members) == len(files) and {item.filename for item in members} == files
                and all(0 < item.file_size < max_bytes for item in members), "Unexpected ZIP inventory or sizes.")
        require(archive.testzip() is None, "ZIP CRC failure.")
        raw = {name: archive.read(name) for name in files}
    validator(raw)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "phase6_gpu"
        staged.mkdir()
        for name, data in raw.items():
            (staged / name).write_bytes(data)
        manifest = {"schema_version": 1, "archive": source.name, "archive_sha256": digest(archive_bytes),
                    "files": {name: {"bytes": len(data), "sha256": digest(data)} for name, data in sorted(raw.items())}}
        (staged / "import-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)


def load_export(directory: Path, *, files=FILES, validator=validate_export):
    raw = {name: (directory / name).read_bytes() for name in files}
    manifest = json.loads((directory / "import-manifest.json").read_bytes())
    require(manifest["schema_version"] == 1 and manifest["files"] ==
            {name: {"bytes": len(data), "sha256": digest(data)} for name, data in raw.items()}, "Import manifest mismatch.")
    return validator(raw)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    import_export(root / "phase6_gpu_evaluation_results.zip", root / "results/phase6_gpu")
