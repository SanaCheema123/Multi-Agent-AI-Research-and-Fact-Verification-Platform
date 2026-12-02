"""Reproduce Phase 6 diagnostics with the cached production checkpoint."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

from app.experiments import summarize
from diagnostics.fact_verification.phase6.assembly import assemble, conflict_diagnostic
from src.config import load_benchmark_settings
from src.schemas import ClaimResult, Evidence
from src.verification.contradiction import opposing_passages
from src.verification.nli import MAX_PAIR_TOKENS, _load_model, decide_verdict, score_pair

ROOT = Path(__file__).resolve().parents[3]
LABELS = ("SUPPORTED", "REFUTED", "NEI")
METHODS = ("full", "sentence", "context")
CLAIM = "Treatment with 5 mg per day of risedronate, compared with placebo, decreased the cumulative incidence of new vertebral fractures by 41% over 3 years (11.3% versus 16.3%; P = .003)."


def evaluation(rows):
    matrix = [[0] * 3 for _ in LABELS]
    for row in rows:
        matrix[LABELS.index(row["gold"])][LABELS.index(row["prediction"])] += 1
    n, accuracy, f1, classes = summarize(matrix)
    return {
        "n": n, "accuracy": accuracy, "macro_f1": f1,
        **{f"macro_{key}": sum(row[key] for row in classes) / 3 for key in ("precision", "recall")},
        "per_class": dict(zip(LABELS, classes, strict=True)),
        "confusion_matrix": matrix, "labels": LABELS,
        "false_support": (matrix[1][0] + matrix[2][0]) / (sum(matrix[1]) + sum(matrix[2])),
        "false_refutation": (matrix[0][1] + matrix[2][1]) / (sum(matrix[0]) + sum(matrix[2])),
        "false_conflict_n": sum(row["opposing"] and row["reference_conflict"] is False for row in rows),
        "false_conflict_denominator": sum(row["reference_conflict"] is False for row in rows),
        "reference_conflict_n": sum(row["reference_conflict"] is True for row in rows),
        "reference_conflicts_flagged": sum(row["opposing"] and row["reference_conflict"] is True for row in rows),
    }


def run():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(4)
    settings = load_benchmark_settings().model_copy(update={"local_models_only": True})
    tokenizer, model, labels = _load_model(settings.nli_model_name, True)
    cap = min(MAX_PAIR_TOKENS, tokenizer.model_max_length, model.config.max_position_embeddings)

    def length(claim, text):
        return len(tokenizer(text, claim, verbose=False)["input_ids"])

    def score(claim, text, key):
        return score_pair(claim, text, settings=settings, evidence_id=key).probabilities

    def compare(claim, passages):
        output = {}
        for method in METHODS:
            start = perf_counter()
            scores, refs, evidence = {}, {}, []
            assembled_scores = {}
            forwards = 0
            for chunk_id, doc_id, full, sentences, indices in passages:
                selected = None
                if method != "full":
                    selected = assemble(claim, doc_id, sentences, indices, lambda text: length(claim, text) <= cap,
                                        context=method == "context")
                    if not selected.text:
                        raise ValueError("No complete retrieved sentence fits the model input.")
                    refs[str(chunk_id)] = selected
                text = selected.text if selected else full
                key = str(chunk_id)
                if selected and selected.sentences in assembled_scores:
                    scores[key] = assembled_scores[selected.sentences]
                else:
                    scores[key] = score(claim, text, key)
                    forwards += 1
                    if selected:
                        assembled_scores[selected.sentences] = scores[key]
                evidence.append(Evidence(evidence_id=key, chunk_id=chunk_id, doc_id=doc_id, title="",
                                         sent_start=indices[0], text=text, retrieval_score=0))
            prediction = decide_verdict(scores, settings)
            result = ClaimResult(claim_id="diagnostic", claim_text=claim, evidence=evidence, verdict=prediction,
                                 nli_scores=scores, confidence=0, nli_model_name=settings.nli_model_name)
            # Inspect opposing raw votes on distinct retrieval inputs even if assembly makes their text identical.
            opposition = opposing_passages(result.model_copy(update={
                "evidence": [row.model_copy(update={"text": passage[2]}) for row, passage in
                             zip(evidence, passages, strict=True)]
            }), settings)
            output[method] = {
                "prediction": prediction, "opposing": bool(opposition),
                "opposition_diagnostics": [conflict_diagnostic(refs[a.evidence_id], refs[b.evidence_id], {}, {})
                                           for a, b in opposition if refs],
                "scores": scores, "seconds": perf_counter() - start, "forwards": forwards,
                "sentence_indices": {key: [ref.index for ref in value.sentences] for key, value in refs.items()},
                "pair_tokens": {row.evidence_id: length(claim, row.text) for row in evidence},
            }
        return output

    data_dir = ROOT / "diagnostics/fact_verification"
    cases = json.loads((data_dir / "challenge.json").read_bytes())["cases"]
    references = {row["case_id"] for row in json.loads((data_dir / "comparability.json").read_bytes())["pairs"]
                  if row["relation"] == "comparable"}
    development = []
    for case in cases:
        # Each vignette passage is one atomic unit. The set supplies no document context.
        passages = [(i, i, item["text"], [item["text"]], [0]) for i, item in enumerate(case["evidence"])]
        development.append({"id": case["id"], "gold": case["expected"], "category": case["category"],
                            "reference_conflict": case["id"] in references, "methods": compare(case["claim"], passages)})

    rows = json.loads((ROOT / "data/scifact_chunks.json").read_bytes())
    chunks = [rows[i] for i in (12263, 12264)]
    doc_id = chunks[0]["doc_id"]
    train_inputs = data_dir / "phase4/prepared/validation.jsonl"
    train_sample = []
    quotas = Counter()
    for line in train_inputs.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if quotas[row["label"]] < 10:
            quotas[row["label"]] += 1
            train_sample.append(row)
    wanted = {doc_id, *(row["doc_id"] for row in train_sample)}
    with (ROOT / "data/scifact/data/corpus.jsonl").open(encoding="utf-8") as stream:
        documents = {doc["doc_id"]: doc["abstract"] for line in stream
                     if (doc := json.loads(line))["doc_id"] in wanted}
    abstract = documents[doc_id]
    train = [
        {"id": row["claim_id"], "doc_id": row["doc_id"], "reference_conflict": None, "origin": row["origin"],
         "gold": LABELS[{"entailment": 0, "contradiction": 1, "neutral": 2}[row["label"]]],
         "methods": compare(row["hypothesis"], [
             (0, row["doc_id"], row["premise"], documents[row["doc_id"]], row["sentence_indices"])
         ])} for row in train_sample
    ]
    passages = [(chunk["chunk_id"], doc_id, chunk["text"], abstract,
                 list(range(chunk["sent_start"], chunk["sent_start"] + 3))) for chunk in chunks]
    original = abstract[8].strip()
    risedronate = compare(CLAIM, passages)
    controls = {}
    for name, hypothesis in (
        ("cited_sentence", original),
        ("dosage_only", original.replace("5 mg/d", "5 mg per day")),
        ("versus_only", original.replace(" vs ", " versus ")),
        ("number_format_only", original.replace("41 %", "41%").replace("11.3 %", "11.3%")),
        ("p_value_spacing_only", original.replace("P= .003", "P = .003")),
        ("extracted_without_parenthetical", CLAIM.split(" (11.3%")[0] + "."),
        ("wrong_number", CLAIM.replace("41%", "99%")),
    ):
        controls[name] = {str(chunk["chunk_id"]): score(hypothesis, chunk["text"], name) for chunk in chunks}
    controls["overlap_sentence_only"] = {"12263": score(CLAIM, original, "overlap")}
    controls["prefix_plus_overlap"] = {
        f"sentences_{i}_8": score(CLAIM, f"{abstract[i]} {original}", f"prefix_{i}") for i in (6, 7)
    }
    return {
        "label_mapping": labels, "token_cap": cap,
        "development_label_counts": dict(Counter(row["gold"] for row in development)),
        "metrics": {method: evaluation([{**row, **row["methods"][method]} for row in development])
                    for method in METHODS},
        "source_train_metrics": {method: evaluation([{**row, **row["methods"][method]} for row in train])
                                 for method in METHODS},
        "latency_seconds": {method: sum(row["methods"][method]["seconds"] for row in development + train)
                            for method in METHODS},
        "forward_counts": {method: sum(row["methods"][method]["forwards"] for row in development + train)
                           for method in METHODS},
        "development": development, "source_train": train, "risedronate": risedronate, "controls": controls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a fresh path.")
    results = run()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
