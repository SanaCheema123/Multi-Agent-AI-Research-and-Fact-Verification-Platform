"""Evaluate zero-shot NLI on supplied gold SciFact evidence pairs."""

import argparse
import csv
import json
import logging
from math import sqrt
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score

from src.config import Settings, load_settings
from src.schemas import Verdict
from src.verification.nli import decide_verdict, require_zero_shot, score_pair

GOLD_LABELS: dict[str, Verdict] = {"SUPPORT": "SUPPORTED", "CONTRADICT": "REFUTED"}
REQUIRED_COLUMNS = {"claim", "evidence", "evidence_id", "gold_label"}


def read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No gold evidence pairs in {path}.")
    for line, row in enumerate(rows, start=2):
        if any(not (row[key] or "").strip() for key in REQUIRED_COLUMNS):
            raise ValueError(f"Missing required value in {path} at CSV record {line}.")
        if row["gold_label"] not in GOLD_LABELS:
            raise ValueError(f"Unknown gold label {row['gold_label']!r} in {path} at CSV record {line}.")
    return rows


def wilson_95(correct: int, total: int) -> list[float]:
    proportion = correct / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    radius = z * sqrt((proportion * (1 - proportion) + z**2 / (4 * total)) / total) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(
    gold: list[Verdict], predictions: list[Verdict], labels: list[Verdict]
) -> dict[str, object]:
    correct = sum(expected == predicted for expected, predicted in zip(gold, predictions, strict=True))
    return {
        "correct": correct,
        "accuracy": correct / len(gold),
        "accuracy_wilson_95_ci": wilson_95(correct, len(gold)),
        "macro_f1_support_contradict": float(
            f1_score(gold, predictions, labels=list(GOLD_LABELS.values()), average="macro", zero_division=0)
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(gold, predictions, labels=labels).tolist(),
        "nei_predictions": predictions.count("NEI"),
    }


def evaluate(settings: Settings, limit: int | None = None) -> dict[str, object]:
    require_zero_shot(settings)
    if limit is not None and limit < 1:
        raise ValueError("The evaluation limit must be at least 1.")
    rows = read_pairs(settings.nli_eval_path)
    gold: list[Verdict] = []
    threshold_predictions: list[Verdict] = []
    binary_predictions: list[Verdict] = []
    for row in rows[:limit]:
        evidence_id = row["evidence_id"]
        scores = score_pair(
            row["claim"], row["evidence"], settings=settings, evidence_id=evidence_id
        )
        gold.append(GOLD_LABELS[row["gold_label"]])
        threshold_predictions.append(decide_verdict({evidence_id: scores.probabilities}, settings))
        # Break exact logit ties in favor of entailment.
        binary_predictions.append(
            "SUPPORTED" if scores.logits["entailment"] >= scores.logits["contradiction"] else "REFUTED"
        )

    return {
        "evaluation": "gold_evidence_pairs",
        "backend": settings.nli_backend,
        "model": settings.nli_model_name,
        "available_pairs": len(rows),
        "evaluated_pairs": len(gold),
        "gold_counts": {label: gold.count(label) for label in GOLD_LABELS.values()},
        "support_threshold": settings.support_threshold,
        "refute_threshold": settings.refute_threshold,
        "thresholded": summarize(gold, threshold_predictions, ["SUPPORTED", "REFUTED", "NEI"]),
        "binary_logit_argmax": summarize(gold, binary_predictions, ["SUPPORTED", "REFUTED"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Evaluate the first N CSV pairs.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    logging.basicConfig(level=logging.WARNING)
    settings = load_settings()
    metrics = evaluate(settings, args.limit)
    output = settings.results_dir / "nli_gold_zero_shot.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Saved gold-evidence NLI metrics to {output}")


if __name__ == "__main__":
    main()
