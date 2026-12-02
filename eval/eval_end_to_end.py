"""Measure retrieval-to-verdict claim verification accuracy on SciFact DEV."""

import argparse
import csv
import json
import logging
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from eval.eval_nli_gold import wilson_95
from eval.scifact import VERDICTS, SciFactClaim, class_counts, load_claims, sample_claims
from src.config import Settings, load_settings
from src.pipeline import EVIDENCE_LIMIT, verify_one_claim
from src.schemas import Verdict

LOGGER = logging.getLogger(__name__)
FINAL_NOTE = "held-out dev slice, evaluated once; test labels are not public"
FINAL_SEED = 7
FINAL_LIMIT = 90


def load_thresholds(settings: Settings, *, final: bool = False) -> tuple[Settings, str]:
    path = settings.results_dir / "thresholds.json"
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        if final:
            raise ValueError("Final evaluation requires the existing TRAIN thresholds.json.") from None
        LOGGER.warning("No threshold file at %s. Using configured support and refute thresholds.", path)
        return settings, "config"
    if data.get("nli_model_name", settings.nli_model_name) != settings.nli_model_name:
        LOGGER.warning("Threshold file %s was tuned using a different NLI model.", path)
    fields = ("support_threshold", "refute_threshold")
    if any(field not in data for field in fields):
        raise ValueError(f"Threshold file {path} must contain support_threshold and refute_threshold.")
    if final and (data.get("split"), *(data[field] for field in fields)) != ("train", 0.4, 0.9):
        raise ValueError("Final evaluation requires the frozen TRAIN cutoffs (support 0.4, refute 0.9).")
    # model_copy would bypass the configured range checks.
    config = dict(settings)
    config.update({field: data[field] for field in fields})
    return Settings.model_validate(config), str(path)


def previously_evaluated_ids(results_dir: Path, dev: list[SciFactClaim]) -> set[str]:
    """Union prediction IDs and reconstruct runs that lack a prediction CSV."""
    seen = set()
    dev_ids = {claim.claim_id for claim in dev}
    for prefix in ("e2e_dev30", "e2e_smoke"):
        csv_paths = sorted(results_dir.glob(f"{prefix}*_predictions.csv"))
        json_paths = sorted(results_dir.glob(f"{prefix}*.json"))
        paired_runs = {path.stem.removesuffix("_predictions") for path in csv_paths}
        for path in csv_paths:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                if "claim_id" not in (reader.fieldnames or []):
                    raise ValueError(f"{path.name} is missing the claim_id column.")
                ids = [row["claim_id"] for row in reader]
            if not ids or len(ids) != len(set(ids)) or not set(ids) <= dev_ids:
                raise ValueError(f"{path.name} must contain unique, known dev IDs.")
            metrics_path = path.with_name(path.stem.removesuffix("_predictions") + ".json")
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
                if metrics.get("evaluated_claims") != len(ids):
                    raise ValueError(f"{path.name} row count does not match its metrics.")
            seen.update(ids)
        for path in json_paths:
            if path.stem in paired_runs:
                continue
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            seed, count = data.get("seed"), data.get("evaluated_claims")
            if data.get("split") != "dev" or type(seed) is not int or type(count) is not int or not 0 < count <= len(dev):
                raise ValueError(f"Cannot reconstruct the dev sample for {path.name}.")
            sample = sample_claims(dev, count, seed)
            if class_counts(sample) != data.get("class_counts"):
                raise ValueError(f"Reconstructed class counts do not match {path.name}.")
            seen.update(claim.claim_id for claim in sample)
    if not seen:
        raise ValueError("No prior dev30 or smoke claim IDs could be established.")
    return seen


def select_claims(
    dev: list[SciFactClaim], limit: int, seed: int, seen: set[str], *, balanced: bool = False
) -> list[SciFactClaim]:
    eligible = [claim for claim in dev if claim.claim_id not in seen]
    if balanced and (limit % len(VERDICTS) or any(
        count < limit // len(VERDICTS) for count in class_counts(eligible).values()
    )):
        raise ValueError(f"Cannot draw a balanced sample of {limit} unseen dev claims.")
    if not eligible:
        raise ValueError("No eligible dev claims remain.")
    selected = sample_claims(eligible, limit, seed)
    assert not seen.intersection(claim.claim_id for claim in selected), "Held-out sample overlaps prior runs."
    if balanced:
        assert set(class_counts(selected).values()) == {limit // len(VERDICTS)}
    return selected


def evaluate(
    settings: Settings, limit: int, seed: int, *, exclude_seen: bool = False, final: bool = False
) -> tuple[dict[str, object], list[dict[str, object]]]:
    dev = load_claims(settings.scifact_data_dir, "dev")
    seen = previously_evaluated_ids(settings.results_dir, dev) if exclude_seen else set()
    selected = select_claims(dev, limit, seed, seen, balanced=final)
    overlap_count = len(seen.intersection(claim.claim_id for claim in selected))
    if exclude_seen:
        print(f"Prior dev IDs excluded: {len(seen)}. Overlap count: {overlap_count}", flush=True)
    gold: list[Verdict] = []
    predictions: list[Verdict] = []
    rows = []
    retrieval_hits = 0
    claims_with_gold = 0
    for index, claim in enumerate(selected, 1):
        result = verify_one_claim(claim.text, claim.claim_id, settings=settings)
        doc_ids = {item.doc_id for item in result.evidence}
        hit = None
        if claim.evidence:
            hit = bool(doc_ids.intersection(claim.evidence))
            retrieval_hits += hit
            claims_with_gold += 1
        gold.append(claim.verdict)
        predictions.append(result.verdict)
        rows.append({
            "claim_id": claim.claim_id,
            "claim_text": claim.text,
            "gold_verdict": claim.verdict,
            "predicted_verdict": result.verdict,
            "confidence": result.confidence,
            "retrieval_hit": hit,
            "gold_doc_ids": json.dumps(sorted(claim.evidence)),
            "claim_result_json": result.model_dump_json(),
        })
        if final and index % 10 == 0:
            print(f"Evaluated {index}/{len(selected)} claims.", flush=True)

    evaluated = len(selected)
    correct = sum(actual == predicted for actual, predicted in zip(gold, predictions, strict=True))
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predictions, labels=VERDICTS, zero_division=0
    )
    metrics = {
        "evaluation": "END-TO-END",
        "split": "dev",
        "seed": seed,
        "available_dev_claims": len(dev),
        "dev_class_counts": class_counts(dev),
        "evaluated_claims": evaluated,
        "class_counts": class_counts(selected),
        "predicted_counts": {label: predictions.count(label) for label in VERDICTS},
        "accuracy": correct / evaluated,
        "accuracy_wilson_95_ci": wilson_95(correct, evaluated),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(VERDICTS)
        },
        "confusion_matrix_labels": VERDICTS,
        "confusion_matrix": confusion_matrix(gold, predictions, labels=VERDICTS).tolist(),
        "retrieval_hit_rate": retrieval_hits / claims_with_gold if claims_with_gold else None,
        "retrieval_hits": retrieval_hits,
        "claims_with_gold": claims_with_gold,
        "retrieval_hit_scope": "Any gold document among the final evidence chunks sent to NLI",
        "retrieval_pool_size": settings.retrieval_pool_size,
        "evidence_limit": EVIDENCE_LIMIT,
        "reranker_model_name": settings.reranker_model_name if settings.use_reranker else None,
        "nli_model_name": settings.nli_model_name,
        "support_threshold": settings.support_threshold,
        "refute_threshold": settings.refute_threshold,
    }
    if exclude_seen:
        metrics.update(excluded_seen_claims=len(seen), overlap_count=overlap_count)
    if final:
        metrics["evaluation_note"] = FINAL_NOTE
    return metrics, rows


def write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def final_run_guard(metrics: Path, predictions: Path):
    lock = metrics.with_suffix(".lock")
    try:
        reservation = lock.open("x")
    except FileExistsError:
        raise ValueError("Final evaluation already has an active reservation.") from None
    try:
        reservation.close()
        if metrics.exists() or predictions.exists():
            raise ValueError("Final outputs already exist. The held-out run cannot be repeated.")
        yield
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Limit the stratified DEV sample.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tag", default="dev")
    parser.add_argument("--exclude-seen", action="store_true", help="Exclude prior dev30 and smoke claims.")
    args = parser.parse_args()
    final = args.tag.casefold() in {"final", "final_heldout"}
    limit = args.limit if args.limit is not None else (FINAL_LIMIT if final else 30)
    seed = args.seed if args.seed is not None else (FINAL_SEED if final else 42)
    if limit < 1:
        parser.error("--limit must be at least 1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.tag):
        parser.error("--tag must begin with a letter or digit and use only letters, digits, _ or -")
    if final and (limit != FINAL_LIMIT or seed != FINAL_SEED):
        parser.error("Final evaluation requires --limit 90 and --seed 7.")

    logging.basicConfig(level=logging.WARNING)
    settings, threshold_source = load_thresholds(load_settings(), final=final)
    tag = "final_heldout" if final else args.tag
    metrics_path = settings.results_dir / f"e2e_{tag}.json"
    predictions_path = settings.results_dir / f"e2e_{tag}_predictions.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    guard = final_run_guard(metrics_path, predictions_path) if final else nullcontext()
    with guard:
        print(f"Thresholds: support={settings.support_threshold}, refute={settings.refute_threshold}", flush=True)
        metrics, rows = evaluate(settings, limit, seed, exclude_seen=args.exclude_seen or final, final=final)
        metrics["threshold_source"] = threshold_source
        payload = json.dumps(metrics, indent=2, allow_nan=False)
        write_predictions(predictions_path, rows)
        metrics_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Saved claim verification metrics to {metrics_path} and predictions to {predictions_path}")


if __name__ == "__main__":
    main()
