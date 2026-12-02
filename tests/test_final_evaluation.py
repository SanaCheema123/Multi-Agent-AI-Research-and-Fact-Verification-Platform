"""Exercise held-out sample selection and error analysis without models."""

import csv
import json
from pathlib import Path

import pytest

from eval.error_analysis import read_misclassifications, render_analysis
from eval.eval_end_to_end import previously_evaluated_ids, select_claims
from eval.scifact import VERDICTS, SciFactClaim, class_counts, sample_claims


def test_exclusion_unions_prediction_ids_and_reconstructed_runs(tmp_path: Path) -> None:
    dev = [
        SciFactClaim(f"{label}-{index}", f"Claim {index}", label, {})
        for label in VERDICTS for index in range(6)
    ]
    (tmp_path / "e2e_dev30_predictions.csv").write_text(
        "claim_id\nSUPPORTED-0\nREFUTED-0\n", encoding="utf-8"
    )
    (tmp_path / "e2e_smoke_predictions.csv").write_text("claim_id\nNEI-0\n", encoding="utf-8")
    legacy_sample = sample_claims(dev, 3, 42)
    (tmp_path / "e2e_dev30_v1.json").write_text(json.dumps({
        "split": "dev", "seed": 42, "evaluated_claims": 3, "class_counts": class_counts(legacy_sample),
    }), encoding="utf-8")
    (tmp_path / "e2e_other_predictions.csv").write_text("claim_id\nunknown\n", encoding="utf-8")
    seen = previously_evaluated_ids(tmp_path, dev)
    assert seen == {"SUPPORTED-0", "REFUTED-0", "NEI-0"} | {claim.claim_id for claim in legacy_sample}
    selected = select_claims(dev, 6, 7, seen, balanced=True)
    assert seen.isdisjoint(claim.claim_id for claim in selected)
    assert class_counts(selected) == dict.fromkeys(VERDICTS, 2)
    with pytest.raises(ValueError, match="balanced sample"):
        select_claims(dev, 18, 7, seen, balanced=True)


def test_missing_prior_ids_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No prior"):
        previously_evaluated_ids(tmp_path, [])


def test_error_analysis_groups_rows_and_escapes_table_cells(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["claim_text", "gold_verdict", "predicted_verdict", "confidence", "claim_result_json"])
        writer.writerows([
            ["Claim | one\ncontinued", "SUPPORTED", "REFUTED", "0.946",
             json.dumps({"evidence": [{"title": "Trial | study"}, {"title": "Other trial"}]})],
            ["Claim two", "NEI", "SUPPORTED", "0.4", '{"evidence":[]}'],
            ["Correct claim", "REFUTED", "REFUTED", "0.9", '{"evidence":[]}'],
        ])
    total, groups = read_misclassifications(path)
    assert total == 3
    assert groups[("SUPPORTED", "REFUTED")][0].top_evidence_title == "Trial | study"
    assert groups[("NEI", "SUPPORTED")][0].top_evidence_title is None
    report = render_analysis(path)
    assert "- Misclassified: 2" in report
    assert "Gold SUPPORTED → predicted REFUTED (1)" in report
    assert "Gold REFUTED → predicted NEI (0)" in report
    table_row = next(row for row in report.splitlines() if row.startswith("| Claim &#124;"))
    assert table_row.count("|") == 6
    assert "Correct claim" not in report and "Other trial" not in report


def test_error_analysis_reports_invalid_embedded_json(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    path.write_text(
        "claim_text,gold_verdict,predicted_verdict,confidence,claim_result_json\n"
        "Claim,SUPPORTED,REFUTED,0.5,{\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="CSV line 2: invalid confidence or claim_result_json"):
        read_misclassifications(path)
