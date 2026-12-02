"""Independently audit the saved Phase 7 GPU comparison."""

import json
import math
from pathlib import Path

from app.phase6_results import (
    check_opposition, check_prediction, check_score, classifications, digest, import_export, load_export, require,
)

RESULT = "phase7_gpu_results.json"
FILES = {RESULT, "run.log", "SHA256SUMS"}
METHOD_NAMES = dict(zip(
    ("full", "context", "context_dedup", "normalized_full", "normalized_context_dedup"),
    ("Full passages", "Bounded context", "Context + deduplication", "Normalized full",
     "Normalized context + deduplication"), strict=True,
))
DATASET_NAMES = {
    "synthetic_development": "Synthetic development", "source_train_pairs": "Source-TRAIN pairs",
    "authored_robustness": "Authored robustness",
}
COUNTS = dict(zip(DATASET_NAMES, (60, 30, 16), strict=True))


def validate_edits(original, expected, edits):
    for edit in edits:
        start, end = edit["start"], edit["end"]
        require(0 <= start <= end <= len(original) and original[start:end] == edit["before"],
                "Transformation offsets or original text disagree.")
        original = original[:start] + edit["after"] + original[end:]
    require(original == expected, "Transformation replay disagrees with scored input.")


def audit_prediction(row, prior):
    check_prediction(row)
    check_opposition(row, prior)
    validate_edits(row["hypothesis"], row["scored_hypothesis"], row["hypothesis_transformations"])
    source = [(e["id"], e["doc_id"], e["original_indices"], e["original_full_passage"]) for e in row["evidence"]]
    require(source == [(e["id"], e["doc_id"], e["original_indices"], e["premise"]) for e in prior["evidence"]],
            "Original evidence or source IDs differ.")
    for evidence in row["evidence"]:
        validate_edits(evidence["original_scored_input"], evidence["premise"], evidence["transformations"])
    require(row["unresolved_review"] is bool(row["opposing"] or prior["opposing"]), "Review flag mismatch.")


def paired(rows, baseline):
    counts = {key: [] for key in ("improved", "regressed", "changed_incorrect",
                                "normalization_remaining_errors", "baseline_opposing_lost_by_method")}
    for row in rows:
        prior = baseline[row["id"]]
        correct = row["gold"] == row["prediction"]
        was_correct = prior["gold"] == prior["prediction"]
        if correct and not was_correct:
            counts["improved"].append(row["id"])
        elif was_correct and not correct:
            counts["regressed"].append(row["id"])
        elif not correct and row["prediction"] != prior["prediction"]:
            counts["changed_incorrect"].append(row["id"])
        if not correct and (row["hypothesis_transformations"] or any(e["transformations"] for e in row["evidence"])):
            counts["normalization_remaining_errors"].append(row["id"])
        if prior["opposing"] and not row["opposing"]:
            counts["baseline_opposing_lost_by_method"].append(row["id"])
    return counts


def validate_export(raw):
    lines = [line.split() for line in raw["SHA256SUMS"].decode("ascii").splitlines()]
    require(len(lines) == 2 and all(len(line) == 2 for line in lines)
            and {line[1] for line in lines} == FILES - {"SHA256SUMS"}, "Invalid Phase 7 checksum list.")
    require(all(digest(raw[name]) == sha for sha, name in lines), "Phase 7 checksum mismatch.")
    data = json.loads(raw[RESULT])
    log = raw["run.log"].decode("utf-8")
    require(f"Saved " in log and RESULT in log, "Missing completion marker.")
    config = data["config"]
    cutoffs = data["production_train_thresholds"]
    require(config["model"] == cutoffs["nli_model_name"] == "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
            and config["revision"] == "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
            and config["id2label"] == {"0": "entailment", "1": "neutral", "2": "contradiction"}
            and (cutoffs["split"], cutoffs["support_threshold"], cutoffs["refute_threshold"]) == ("train", .4, .9),
            "Unexpected frozen profile.")
    require(all(set(data[key]) == set(METHOD_NAMES) for key in ("metrics", "predictions", "paired", "risedronate", "performance")),
            "Unexpected methods.")
    reference = {key: {row["id"]: row for row in rows} for key, rows in data["predictions"]["full"].items()}
    metrics, changes = {}, {}
    for method in METHOD_NAMES:
        datasets = data["predictions"][method]
        require(datasets.keys() == COUNTS.keys(), "Dataset inventory differs.")
        metrics[method], changes[method] = {}, {}
        for key, count in COUNTS.items():
            rows = datasets[key]
            baseline = reference[key]
            require(len(rows) == len(baseline) == count and {r["id"] for r in rows} == baseline.keys(), "Case IDs differ.")
            for row in rows:
                prior = baseline[row["id"]]
                require(all(row[f] == prior[f] for f in ("gold", "category", "hypothesis", "reference_conflict")),
                        "Reference labels or claim differ across methods.")
                audit_prediction(row, prior)
            metrics[method][key] = classifications(rows)
            changes[method][key] = paired(rows, baseline)
        regression = data["risedronate"][method]
        audit_prediction(regression, data["risedronate"]["full"])
        require([(e["id"], e["doc_id"]) for e in regression["evidence"]] == [("12263", 19878070), ("12264", 19878070)],
                "Risedronate provenance differs.")
        rows = [row for group in datasets.values() for row in group] + [regression]
        performance = data["performance"][method]
        require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in performance.values())
                and performance["forwards"] == sum(r["forwards"] for r in rows)
                and performance["reused_pairs"] == sum(r["reuse_count"] for r in rows)
                and math.isclose(performance["latency_seconds_per_case_mean"],
                                 sum(r["seconds"] for r in rows) / len(rows), abs_tol=1e-10)
                and f'{method}: {len(rows)} cases, {performance["forwards"]} forwards' in log,
                "Inference counts or latency disagree.")
    require(metrics == data["metrics"] and changes == data["paired"], "Saved metrics or paired outcomes disagree.")
    require(len(data["ablations"]) == len({(r["variant"], r["source_id"]) for r in data["ablations"]}) == 21,
            "Ablation inventory differs.")
    for row in data["ablations"]:
        check_score(row)
    return {**data, "metrics": metrics, "paired": changes}


def load_phase7(directory):
    return load_export(directory, files=FILES, validator=validate_export)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    source = root / "phase7_gpu_evaluation_results.zip"
    import_export(source, root / "results/phase7_gpu", files=FILES, validator=validate_export)
