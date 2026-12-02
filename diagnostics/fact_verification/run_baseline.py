"""Run the unchanged NLI policy on the isolated synthetic challenge set."""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from eval.scifact import VERDICTS
from src.config import DEFAULT_NLI_MODEL, load_benchmark_settings
from src.schemas import Evidence
from src.verification.nli import decide_verdict, verify_claim


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def check_data(cases: list[dict], data_dir: Path) -> dict:
    ids = [case["id"] for case in cases]
    pairs = [
        (normalize(case["claim"]), normalize(item["text"]))
        for case in cases for item in case["evidence"]
    ]
    if len(cases) < 60 or len(set(ids)) != len(ids) or len(set(pairs)) != len(pairs):
        raise ValueError("Expected at least 60 cases and unique IDs and normalized claim-passage pairs.")
    if any(
        not normalize(case["claim"]) or not case["rationale"].strip()
        or case["expected"] not in VERDICTS or not case["evidence"]
        or any(item["expected"] not in VERDICTS or not normalize(item["text"]) for item in case["evidence"])
        for case in cases
    ):
        raise ValueError("All cases require valid labels, claim text, evidence, and a rationale.")
    claims = {claim for claim, _ in pairs}
    overlap = {}
    for split in ("train", "dev", "test"):
        with (data_dir / f"claims_{split}.jsonl").open(encoding="utf-8-sig") as stream:
            split_claims = {normalize(json.loads(line)["claim"]) for line in stream if line.strip()}
        overlap[split] = len(claims & split_claims)
    if any(overlap.values()):
        raise ValueError(f"Diagnostic claims overlap SciFact: {overlap}.")
    return {
        "unique_case_ids": len(set(ids)),
        "unique_normalized_claims": len(claims),
        "unique_normalized_claim_passage_pairs": len(set(pairs)),
        "exact_normalized_claim_overlap_with_scifact": overlap,
    }


def evaluate(cases: list[dict], settings) -> dict:
    predictions = []
    categories = defaultdict(Counter)
    for row_number, case in enumerate(cases):
        passages = [
            Evidence(
                evidence_id=f"{case['id']}-{index}", chunk_id=row_number * 10 + index,
                doc_id=row_number * 10 + index, title="Synthetic diagnostic passage",
                sent_start=0, text=item["text"], retrieval_score=0.0,
            )
            for index, item in enumerate(case["evidence"])
        ]
        prediction, scores = verify_claim(case["claim"], passages, settings=settings)
        pairs = []
        for passage, item in zip(passages, case["evidence"], strict=True):
            pair_scores = scores[passage.evidence_id]
            pairs.append({
                **item, "scores": pair_scores,
                "predicted": decide_verdict({passage.evidence_id: pair_scores}, settings),
                "highest_nli_label": max(pair_scores, key=pair_scores.__getitem__),
            })
        categories[case["category"]]["total"] += 1
        categories[case["category"]]["correct"] += prediction == case["expected"]
        predictions.append({
            **case, "evidence": pairs, "predicted": prediction,
            "max_entailment": max(pair["scores"]["entailment"] for pair in pairs),
            "max_contradiction": max(pair["scores"]["contradiction"] for pair in pairs),
        })
    gold = [row["expected"] for row in predictions]
    predicted = [row["predicted"] for row in predictions]
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=VERDICTS, zero_division=0,
    )
    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": float(f1.mean()),
        "class_counts": dict(Counter(gold)),
        "per_class": {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(VERDICTS, precision, recall, f1, support, strict=True)
        },
        "confusion_matrix_labels": VERDICTS,
        "confusion_matrix": confusion_matrix(gold, predicted, labels=VERDICTS).tolist(),
        "per_category": dict(categories),
        "incorrect_ids": [row["id"] for row in predictions if row["predicted"] != row["expected"]],
        "predictions": predictions,
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    output = HERE / "baseline_results.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}.")
    settings = load_benchmark_settings()
    if (settings.nli_backend, settings.nli_model_name, settings.support_threshold,
        settings.refute_threshold) != ("zero_shot", DEFAULT_NLI_MODEL, 0.4, 0.9):
        raise ValueError("The configured NLI model and cutoffs do not match the requested baseline.")
    dataset = json.loads((HERE / "challenge.json").read_text(encoding="utf-8"))
    checks = check_data(dataset["cases"], settings.scifact_data_dir)
    result = {
        "provenance": dataset["provenance"],
        "scope": "Supplied synthetic evidence only. Retrieval and the question-to-report graph are bypassed.",
        "settings": {"nli_model": settings.nli_model_name, "support_threshold": settings.support_threshold,
                     "refute_threshold": settings.refute_threshold},
        "dataset_checks": checks,
        **evaluate(dataset["cases"], settings),
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(result['predictions'])} diagnostic predictions to {output}")


if __name__ == "__main__":
    main()
