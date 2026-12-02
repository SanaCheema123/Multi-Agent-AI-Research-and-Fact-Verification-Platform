"""Phase 3 development replay and guarded future independent evaluation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

from diagnostics.fact_verification.compare_policies import replay, summarize
from diagnostics.fact_verification.phase3.scope import automatic_assessment, compare_scopes, gated_decision
from diagnostics.fact_verification.policies import classify
from eval.scifact import VERDICTS
from src.config import Settings
from src.verification.nli import score_pair


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def revision(model):
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def memory():
    try:
        import psutil

        info = psutil.Process().memory_info()
        return {"rss_bytes": info.rss, "peak_working_set_bytes": getattr(info, "peak_wset", None)}
    except ImportError:
        return {"rss_bytes": None, "peak_working_set_bytes": None}


def supplied_pairs(entries, case_key="case_id", relation_key="relation"):
    pairs = {}
    for entry in entries:
        case = pairs.setdefault(entry[case_key], {})
        case[frozenset(entry["evidence_ids"])] = entry[relation_key]
    return pairs


def evaluate(cases, settings, scopes, oracle=None):
    rows = {name: [] for name in ("P0", "P3", "P3-Auto", "P4-Auto")}
    if oracle is not None:
        rows["P4-Oracle"] = []
    comparisons, assessments, timings = [], [], []
    for case in cases:
        key = case["id"]
        evidence = case["evidence"]
        ids = [item["id"] for item in evidence]
        passages = [(item["id"], item["scores"]) for item in evidence]
        supplied = scopes.get(key, {})
        auto_pairs = {}
        for left, right in combinations(evidence, 2):
            pair = frozenset((left["id"], right["id"]))
            # No grounded structured fields are available from the free-text extractor.
            relation = compare_scopes({}, {}, left["text"], right["text"])
            if relation != "unknown":
                auto_pairs[pair] = relation
            comparisons.append({"case_id": key, "pair": sorted(pair), "automatic": relation,
                                "supplied": supplied.get(pair, "unknown")})
        blocked = {}
        for item in evidence:
            started = perf_counter()
            assessment = automatic_assessment(case["claim"], item["id"], item["text"], settings, score_pair)
            timings.append(perf_counter() - started)
            assessments.append({"id": item["id"], **assessment})
            if assessment["adequacy"] == "unresolved_probe":
                blocked[item["id"]] = assessment["adequacy"]
        p0 = classify("P0", passages, settings)
        p4, audit = gated_decision(passages, settings, auto_pairs, blocked)
        decisions = {
            "P0": (p0, {}), "P3": (classify("P3", passages, settings, supplied), {}),
            "P3-Auto": (classify("P3", passages, settings, auto_pairs), {}), "P4-Auto": (p4, audit),
        }
        if oracle is not None:
            decisions["P4-Oracle"] = gated_decision(
                passages, settings, supplied, {item: oracle[item] for item in ids if item in oracle},
            )
        for name, (decision, details) in decisions.items():
            rows[name].append({
                "id": key, "expected": case["expected"], "category": case["category"],
                "baseline": p0.verdict, **asdict(decision), **details,
            })
    metrics = {}
    for name, values in rows.items():
        metrics[name] = summarize(values)
        conflict = [row for row in values if row["category"] == "conflicting_evidence"]
        detected = Counter(row["reason"] for row in conflict)
        metrics[name]["conflict_verdicts"] = {
            "correct": sum(row["verdict"] == row["expected"] for row in conflict), "total": len(conflict),
            "confirmed": detected["unresolved_comparable_conflict"],
            "potential": detected["potential_conflict_comparability_unknown"],
        }
    return {
        "policies": metrics, "automatic_assessments": assessments, "comparability": comparisons,
        "performance": {
            "additional_nli_calls": len(timings),
            "additional_calls_per_claim": len(timings) / len(cases),
            "cold_first_probe_seconds": timings[0] if timings else None,
            "warm_mean_probe_seconds": sum(timings[1:]) / len(timings[1:]) if len(timings) > 1 else None,
            "total_probe_seconds": sum(timings), **memory(),
        },
    }


def reviewed_cases(packet):
    if packet.get("status") != "human_review_complete":
        raise ValueError("Independent evaluation is pending genuine human review.")
    expected = read(HERE / "blind_review.json")["cases"]
    rows = packet["cases"]
    projection = [{key: row[key] for key in ("id", "claim", "evidence")} for row in rows]
    if projection != [{key: row[key] for key in ("id", "claim", "evidence")} for row in expected]:
        raise ValueError("The reviewed input does not match the frozen blind packet.")
    for row in rows:
        reviews = [row[role] for role in ("reviewer_1", "reviewer_2", "adjudicator")]
        ids = [review.get("reviewer_id") for review in reviews]
        if not all(isinstance(key, str) and key.strip() for key in ids) or len(set(ids)) != 3:
            raise ValueError(f"Three distinct reviewer identities are required for {row['id']}.")
        for review in reviews:
            if review["overall_verdict"] not in VERDICTS or not (review["overall_rationale"] or "").strip():
                raise ValueError(f"Incomplete verdict review for {row['id']}.")
            for item in row["evidence"]:
                label = review["passages"][item["id"]]
                if label["verdict"] not in VERDICTS or not (label["rationale"] or "").strip():
                    raise ValueError(f"Incomplete passage review for {item['id']}.")
            expected_pairs = {frozenset((a["id"], b["id"])) for a, b in combinations(row["evidence"], 2)}
            pairs = review["comparability"]
            if (
                len(pairs) != len(expected_pairs)
                or {frozenset(pair["evidence_ids"]) for pair in pairs} != expected_pairs
                or any(pair["relation"] not in {"comparable", "non_comparable", "unknown"}
                       or not (pair["rationale"] or "").strip() for pair in pairs)
            ):
                raise ValueError(f"Incomplete comparability review for {row['id']}.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path, help="Human-adjudicated copy of the blind packet.")
    args = parser.parse_args()
    start = perf_counter()
    baseline = read(HERE.parent / "baseline_results.json")
    saved = baseline["settings"]
    settings = Settings(nli_model_name=saved["nli_model"], support_threshold=saved["support_threshold"],
                        refute_threshold=saved["refute_threshold"])
    if args.reviewed:
        manifest = read(HERE / "freeze_manifest.json")
        if any(digest(ROOT / path) != sha for path, sha in manifest["sha256"].items()):
            raise ValueError("Inputs or policy code changed since freeze.")
        output = HERE / "independent_results.json"
        if output.exists():
            raise FileExistsError(output)
        if not manifest["nli_cached_revision"] or revision(settings.nli_model_name) != manifest["nli_cached_revision"]:
            raise ValueError("Cached checkpoint revision is unavailable or differs from the freeze.")
        reviewed = reviewed_cases(read(args.reviewed))
        cases = [{
            "id": row["id"], "claim": row["claim"], "category": "independent",
            "expected": row["adjudicator"]["overall_verdict"], "evidence": [{
                **item, "scores": score_pair(row["claim"], item["text"], settings=settings,
                                             evidence_id=item["id"]).probabilities,
            } for item in row["evidence"]],
        } for row in reviewed]
        scopes = supplied_pairs([{**pair, "case_id": row["id"]} for row in reviewed
                                 for pair in row["adjudicator"]["comparability"]
                                 if pair["relation"] != "unknown"])
        result = evaluate(cases, settings, scopes)
        result["status"] = "scored from a supplied completed review packet; reviewer identity is not independently authenticated"
    else:
        output = HERE / "development_results.json"
        if output.exists():
            raise FileExistsError(output)
        cases = [{
            **case, "evidence": [{**item, "id": f"{case['id']}-{i}"}
                                 for i, item in enumerate(case["evidence"])],
        } for case in baseline["predictions"]]
        scopes = supplied_pairs(read(HERE.parent / "comparability.json")["pairs"])
        oracle = {item["evidence_id"]: item["rationale"]
                  for item in read(HERE / "development_scope.json")["vetoes"]}
        if any(row["verdict"] != row["baseline"] for row in replay("P0", cases, settings, {})):
            raise ValueError("P0 did not reproduce the saved development predictions.")
        result = evaluate(cases, settings, scopes, oracle)
        if result["policies"]["P3"]["confusion_matrix"] != read(
            HERE.parent / "policy_comparison.json"
        )["policies"]["P3"]["confusion_matrix"]:
            raise ValueError("Frozen Phase 2 P3 metrics did not replay.")
        result["status"] = "synthetic development only; the fresh validation set was not scored"
    result["settings"] = saved
    result["nli_cached_revision"] = revision(settings.nli_model_name)
    result["performance"]["run_seconds"] = perf_counter() - start
    write(output, result)
    print(f"Saved {output.name}.")


if __name__ == "__main__":
    main()
