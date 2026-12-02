"""Replay saved NLI probabilities. No model loading or inference."""

import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from diagnostics.fact_verification.policies import classify
from eval.scifact import VERDICTS
from src.config import Settings


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summarize(rows):
    gold = [row["expected"] for row in rows]
    predicted = [row["verdict"] for row in rows]
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=VERDICTS, zero_division=0,
    )
    definitive = [row for row in rows if row["verdict"] != "NEI"]
    correct = sum(row["expected"] == row["verdict"] for row in rows)
    categories = defaultdict(Counter)
    for row in rows:
        counts = categories[row["category"]]
        counts["total"] += 1
        counts["correct"] += row["expected"] == row["verdict"]
    return {
        "total": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(VERDICTS, precision, recall, f1, support, strict=True)
        },
        "confusion_matrix": confusion_matrix(gold, predicted, labels=VERDICTS).tolist(),
        "false_supports": sum(row["verdict"] == "SUPPORTED" and row["expected"] != "SUPPORTED" for row in rows),
        "false_refutations": sum(row["verdict"] == "REFUTED" and row["expected"] != "REFUTED" for row in rows),
        "definitive_count": len(definitive),
        "definitive_coverage": len(definitive) / len(rows),
        "abstention_rate": (len(rows) - len(definitive)) / len(rows),
        "accuracy_among_definitive": (
            sum(row["verdict"] == row["expected"] for row in definitive) / len(definitive)
            if definitive else None
        ),
        "per_category": dict(categories),
        "corrected_baseline_errors": [row["id"] for row in rows if row["baseline"] != row["expected"] == row["verdict"]],
        "introduced_errors": [row["id"] for row in rows if row["baseline"] == row["expected"] != row["verdict"]],
        "remaining_errors": [row["id"] for row in rows if row["baseline"] != row["expected"] != row["verdict"]],
        "correct_definitive_to_nei": [
            row["id"] for row in rows if row["baseline"] == row["expected"] != "NEI" and row["verdict"] == "NEI"
        ],
        "decisions": rows,
    }


def replay(policy, cases, settings, scopes):
    rows = []
    for case in cases:
        case_id = case["id"]
        passages = [(f"{case_id}-{index}", entry["scores"]) for index, entry in enumerate(case["evidence"])]
        decision = classify(policy, passages, settings, scopes.get(case_id))
        rows.append({
            "id": case_id, "expected": case["expected"], "category": case["category"],
            "baseline": case["predicted"], **asdict(decision),
        })
    return rows


def main():
    challenge_path = HERE / "challenge.json"
    baseline_path = HERE / "baseline_results.json"
    scope_path = HERE / "comparability.json"
    thresholds_path = ROOT / "results" / "thresholds.json"
    baseline = read(baseline_path)
    cases = baseline["predictions"]
    challenge = read(challenge_path)["cases"]
    projection = [
        {**{key: row[key] for key in ("id", "category", "claim", "expected", "rationale")},
         "evidence": [{key: item[key] for key in ("text", "expected")} for item in row["evidence"]]}
        for row in cases
    ]
    if len(cases) != 60 or challenge != projection:
        raise ValueError("Phase 1 probability records do not match the 60-case challenge.")
    stored = baseline["settings"]
    thresholds = read(thresholds_path)
    if thresholds["split"] != "train" or any(
        stored[key] != thresholds[key] for key in ("support_threshold", "refute_threshold")
    ):
        raise ValueError("The saved Phase 1 settings do not match the frozen TRAIN cutoffs.")
    settings = Settings(
        nli_model_name=stored["nli_model"],
        support_threshold=stored["support_threshold"], refute_threshold=stored["refute_threshold"],
    )
    p0 = replay("P0", cases, settings, {})
    mismatches = [row["id"] for row in p0 if row["verdict"] != row["baseline"]]
    if mismatches:
        raise ValueError(f"P0 did not reproduce Phase 1 verdicts: {mismatches}")
    annotation = read(scope_path)
    scopes = defaultdict(dict)
    known_ids = {case["id"] for case in cases}
    for entry in annotation["pairs"]:
        pair = frozenset(entry["evidence_ids"])
        if entry["case_id"] not in known_ids or pair in scopes[entry["case_id"]]:
            raise ValueError("Unknown case ID or duplicate pair annotation.")
        scopes[entry["case_id"]][pair] = entry["relation"]
    sources = [
        challenge_path, baseline_path, scope_path, thresholds_path, HERE / "run_baseline.py",
        ROOT / "results" / "e2e_final_heldout.json", ROOT / "results" / "e2e_final_heldout_predictions.csv",
        ROOT / "src" / "verification" / "nli.py", ROOT / "src" / "pipeline.py", ROOT / "src" / "config.py",
    ]
    result = {
        "scope": "Synthetic development replay. No new inference, tuning, or human validation.",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "input_sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sources},
        "settings": stored,
        "p0_reproduced": len(p0),
        "confusion_matrix_labels": VERDICTS,
        "comparability_provenance": annotation["provenance"],
        "policies": {"P0": summarize(p0), **{
            policy: summarize(replay(policy, cases, settings, scopes)) for policy in ("P1", "P2", "P3")
        }},
        "without_comparability_annotations": {
            policy: summarize(replay(policy, cases, settings, {})) for policy in ("P2", "P3")
        },
    }
    output = HERE / "policy_comparison.json"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"P0 reproduced {len(p0)} verdicts. Saved results to {output}.")


if __name__ == "__main__":
    main()
