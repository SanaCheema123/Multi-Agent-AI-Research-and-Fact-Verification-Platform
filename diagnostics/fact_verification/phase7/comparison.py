"""Phase 7 evaluation inputs and paired summaries, packaged with the frozen GPU runner."""

from dataclasses import asdict
from normalization import normalize


def robustness_inputs(read):
    return [
        {"id": row["id"], "category": row["category"], "gold": row["gold"],
         "hypothesis": row["claim"], "reference_conflict": row.get("reference_conflict"),
         "rationale": row["rationale"], "provenance": "author-constructed synthetic control",
         "passages": [(p["id"], row["doc_id"], " ".join(row["sentences"][i] for i in p["indices"]),
                       row["sentences"], p["indices"]) for p in row["passages"]]}
        for row in read("data/robustness.json")["cases"]
    ]


def scored_input(text, method):
    if not method.startswith("normalized_"):
        return text, []
    result = normalize(text)
    return result.text, [asdict(event) for event in result.transformations]


def paired_results(predictions):
    baseline = predictions["full"]
    result = {}
    for method, datasets in predictions.items():
        result[method] = {}
        for name, rows in datasets.items():
            by_id = {row["id"]: row for row in baseline[name]}
            pairs = {"improved": [], "regressed": [], "changed_incorrect": [],
                     "normalization_remaining_errors": [], "baseline_opposing_lost_by_method": []}
            for row in rows:
                prior = by_id[row["id"]]
                correct, previous = row["prediction"] == row["gold"], prior["prediction"] == prior["gold"]
                if correct and not previous:
                    pairs["improved"].append(row["id"])
                elif previous and not correct:
                    pairs["regressed"].append(row["id"])
                elif not correct and prior["prediction"] != row["prediction"]:
                    pairs["changed_incorrect"].append(row["id"])
                if not correct and (row["hypothesis_transformations"]
                                    or any(item["transformations"] for item in row["evidence"])):
                    pairs["normalization_remaining_errors"].append(row["id"])
                row["unresolved_review"] = bool(prior["opposing"] or row["opposing"])
                if prior["opposing"] and not row["opposing"]:
                    pairs["baseline_opposing_lost_by_method"].append(row["id"])
            result[method][name] = pairs
    return result
