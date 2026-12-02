"""Group misclassified claims from a retrieval-to-verdict predictions CSV."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from string import punctuation

from eval.scifact import VERDICTS
from src.config import REPO_ROOT

REQUIRED_COLUMNS = {"claim_text", "gold_verdict", "predicted_verdict", "confidence", "claim_result_json"}
PUNCTUATION = re.compile(f"[{re.escape(punctuation)}]")


@dataclass(frozen=True)
class Misclassification:
    claim: str
    confidence: str
    top_evidence_title: str | None


def read_misclassifications(path: Path) -> tuple[int, dict[tuple[str, str], list[Misclassification]]]:
    groups = defaultdict(list)
    total = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}.")
        for row in reader:
            total += 1
            gold, predicted = row["gold_verdict"], row["predicted_verdict"]
            location = f"CSV line {reader.line_num}"
            if None in row or gold not in VERDICTS or predicted not in VERDICTS:
                raise ValueError(f"{location}: invalid prediction row.")
            if gold == predicted:
                continue
            claim, confidence = row["claim_text"], row["confidence"]
            try:
                score = float(confidence)
                result = json.loads(row["claim_result_json"])
            except (TypeError, ValueError, RecursionError):
                raise ValueError(f"{location}: invalid confidence or claim_result_json.") from None
            if not claim or not claim.strip() or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{location}: invalid claim text or confidence.")
            evidence = result.get("evidence") if isinstance(result, dict) else None
            if not isinstance(evidence, list):
                raise ValueError(f"{location}: expected an evidence list.")
            title = None
            if evidence:
                title = evidence[0].get("title") if isinstance(evidence[0], dict) else None
                if not isinstance(title, str) or not title.strip():
                    raise ValueError(f"{location}: top evidence title is missing.")
            groups[(gold, predicted)].append(Misclassification(claim, confidence, title))
    if not total:
        raise ValueError("Predictions CSV contains no rows.")
    return total, dict(groups)


def _cell(value: str) -> str:
    return PUNCTUATION.sub(lambda match: f"&#{ord(match[0])};", " ".join(value.split()))


def render_analysis(path: Path) -> str:
    total, groups = read_misclassifications(path)
    errors = sum(map(len, groups.values()))
    lines = [
        "# Retrieval-to-verdict claim verification error analysis", "", f"Predictions file: {_cell(path.name)}", "",
        f"- Evaluated claims: {total}", f"- Correct: {total - errors}", f"- Misclassified: {errors}",
    ]
    for gold in VERDICTS:
        for predicted in VERDICTS:
            if gold == predicted:
                continue
            items = groups.get((gold, predicted), [])
            lines.extend(["", f"## Gold {gold} → predicted {predicted} ({len(items)})", ""])
            if not items:
                lines.append("None")
                continue
            lines.extend(["| Claim | Gold | Predicted | Max pair score | Top retrieved evidence title |",
                          "| --- | --- | --- | --- | --- |"])
            for item in items:
                lines.append(
                    f"| {_cell(item.claim)} | {gold} | {predicted} | {_cell(item.confidence)} "
                    f"| {_cell(item.top_evidence_title or 'None')} |"
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_ROOT / "results"
    parser.add_argument("predictions", nargs="?", type=Path, default=results / "e2e_final_heldout_predictions.csv")
    parser.add_argument("--output", type=Path, default=results / "error_analysis.md")
    args = parser.parse_args()
    try:
        report = render_analysis(args.predictions)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error analysis failed: {error}\n")
    print(f"Saved error analysis to {args.output}")


if __name__ == "__main__":
    main()
