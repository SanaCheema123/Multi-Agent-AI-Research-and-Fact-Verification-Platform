"""Experimental GPU scoring on frozen Phase 6 inputs. No training or web app dependencies."""

from collections import Counter
from dataclasses import asdict
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace

from assembly import assemble, conflict_diagnostic
from metrics import summarize
from production_nli import _infer_pair, decide_verdict, label_indices
from scope import Field
from verify_package import ROOT, read, verify

LABELS = ("SUPPORTED", "REFUTED", "NEI")
METHODS = ("full", "sentence", "context", "context_dedup")
GOLD = dict(zip(("entailment", "contradiction", "neutral"), LABELS, strict=True))


def fraction(a, b):
    return a / b if b else None


def evaluate(rows):
    matrix = [[0] * 3 for _ in LABELS]
    for row in rows:
        matrix[LABELS.index(row["gold"])][LABELS.index(row["prediction"])] += 1
    n, accuracy, f1, classes = summarize(matrix)
    positive = [row for row in rows if row["reference_conflict"] is True]
    negative = [row for row in rows if row["reference_conflict"] is False]
    return {
        "samples": n, "accuracy": accuracy, "macro_f1": f1,
        **{f"macro_{metric}": sum(item[metric] for item in classes) / 3 for metric in ("precision", "recall")},
        "per_class": dict(zip(LABELS, classes, strict=True)), "nei_recall": classes[2]["recall"],
        "confusion_matrix": matrix, "labels_actual_rows_predicted_columns": LABELS,
        "false_support_rate_among_gold_non_support": fraction(matrix[1][0] + matrix[2][0], sum(matrix[1]) + sum(matrix[2])),
        "false_refutation_rate_among_gold_non_refute": fraction(matrix[0][1] + matrix[2][1], sum(matrix[0]) + sum(matrix[2])),
        "synthetic_conflict_reference_positive": len(positive),
        "synthetic_conflict_reference_negative": len(negative),
        "opposing_vote_false_conflict_rate": fraction(sum(row["opposing"] for row in negative), len(negative)),
        "opposing_vote_conflict_recall": fraction(sum(row["opposing"] for row in positive), len(positive)),
    }


def run():
    import torch
    import psutil
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime. CPU fallback is disabled.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    sync = torch.cuda.synchronize
    config = read("config.json")
    settings = SimpleNamespace(**read("data/thresholds.json"))
    start = perf_counter()
    snapshot = Path(snapshot_download(repo_id=config["model"], revision=config["revision"],
                                      allow_patterns=list(config["model_files_sha256"])))
    for name, expected in config["model_files_sha256"].items():
        with (snapshot / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Pinned checkpoint file hash mismatch: {name}")
    load_started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    tokenizer.truncation_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).to(device).float().eval()
    if {str(key): label for key, label in model.config.id2label.items()} != config["id2label"]:
        raise ValueError("Checkpoint label mapping mismatch.")
    loaded = tokenizer, model, label_indices(model.config.id2label)
    cap = min(config["max_pair_tokens"], tokenizer.model_max_length, model.config.max_position_embeddings)
    sync()
    setup = {"download_cache_and_hash_seconds": load_started - start, "model_load_seconds": perf_counter() - load_started}

    def tokens(premise, hypothesis):
        return len(tokenizer(premise, hypothesis, verbose=False)["input_ids"])

    def score(premise, hypothesis, evidence_id):
        return asdict(_infer_pair(hypothesis, premise, loaded, device, evidence_id))

    def vote(scores):
        e, n, c = (scores[key] for key in ("entailment", "neutral", "contradiction"))
        if e >= settings.support_threshold and e > max(n, c):
            return "SUPPORTED"
        if c >= settings.refute_threshold and c > e:
            return "REFUTED"
        return "NEI"

    docs = read("data/documents.json")
    r = read("data/risedronate.json")
    references = {row["case_id"]: row for row in read("data/comparability.json")["pairs"]}
    datasets = {
        "synthetic_development": [
            {"id": row["id"], "category": row["category"], "gold": row["expected"],
             "hypothesis": row["claim"],
             "reference_conflict": True if row["id"] in references else False if len(row["evidence"]) == 1 else None,
             "passages": [(f'{row["id"]}-{i}', i, item["text"], [item["text"]], [0])
                          for i, item in enumerate(row["evidence"])]}
            for row in read("data/challenge.json")["cases"]
        ],
        "source_train_pairs": [
            {"id": f'{row["claim_id"]}:{i}', "category": row["origin"], "gold": GOLD[row["label"]],
             "hypothesis": row["hypothesis"], "reference_conflict": None,
             "passages": [(str(i), row["doc_id"], row["premise"],
                           docs[str(row["doc_id"])]["sentences"], row["sentence_indices"])]}
            for i, row in enumerate(read("data/source_train.json"))
        ],
    }
    r_passages = [(str(row["chunk_id"]), row["doc_id"], row["text"], docs[str(row["doc_id"])]["sentences"],
                   row["sentence_indices"]) for row in r["chunks"]]
    r_case = {"id": "risedronate", "hypothesis": r["verification_hypothesis"], "passages": r_passages}

    def predict(case, method):
        hypothesis = case["hypothesis"]
        start = perf_counter()
        evidence, cache, refs = [], {}, {}
        for key, doc_id, full, sentences, indices in case["passages"]:
            selection = assemble(hypothesis, doc_id, sentences, indices, lambda text: tokens(text, hypothesis) <= cap,
                                 context=method in ("context", "context_dedup"), radius=config["scope_radius"],
                                 max_sentences=config["max_context_sentences"]) if method != "full" else None
            if selection and not selection.text:
                raise ValueError(f"No complete sentence fits: {case['id']}/{key}.")
            refs[key] = selection
            text = selection.text if selection else full
            # Baseline retains production's exact-text reuse. The experimental dedup ablation keys on source identity.
            identity = text if method == "full" else selection.sentences if method == "context_dedup" else key
            reused = identity in cache
            if not reused:
                cache[identity] = score(text, hypothesis, key)
            pair_tokens = tokens(text, hypothesis)
            evidence.append({"id": key, "doc_id": doc_id, "original_indices": indices,
                             "scored_indices": [item.index for item in selection.sentences] if selection else indices,
                             "anchor": selection.anchor.index if selection else None, "premise": text,
                             "pair_tokens": pair_tokens, "scored_tokens": min(pair_tokens, cap),
                             "reused": reused, **cache[identity]})
        pairs = []
        for a in evidence:
            for b in evidence:
                if (a["id"] == b["id"] or vote(a["probabilities"]) != "SUPPORTED"
                        or vote(b["probabilities"]) != "REFUTED"):
                    continue
                if method == "full" and a["premise"] == b["premise"]:
                    continue
                left, right = refs[a["id"]], refs[b["id"]]
                reference = references.get(case["id"])
                relation = conflict_diagnostic(left, right, {}, {}) if left and right else "unknown"
                if case["id"] == "risedronate" and method == "full":
                    # Review whether opposing full passages share an exact provenance-anchored sentence.
                    anchors = [assemble(hypothesis, doc, source, ids, lambda text: tokens(text, hypothesis) <= cap)
                               for _, doc, _, source, ids in case["passages"]]
                    relation = conflict_diagnostic(*anchors, {}, {})
                pairs.append({"supported": a["id"], "refuted": b["id"], "experimental_scope": relation,
                              "analyst_scope_reference": reference["relation"] if reference else None})
        sync()
        return {
            **{key: value for key, value in case.items() if key != "passages"},
            "prediction": decide_verdict({row["id"]: row["probabilities"] for row in evidence}, settings),
            "evidence": evidence, "opposing": bool(pairs), "opposing_pairs": pairs, "forwards": len(cache),
            "reuse_count": len(evidence) - len(cache), "seconds": perf_counter() - start,
        }

    predictions, metrics, performance, regression = {}, {}, {}, {}
    for method in METHODS:
        predict(r_case, method)  # Unmeasured warm-up before each method.
        torch.cuda.reset_peak_memory_stats()
        process = psutil.Process()
        rss = [process.memory_info().rss]
        available = [psutil.virtual_memory().available]
        stop = Event()

        def sample():
            while not stop.wait(.02):
                rss.append(process.memory_info().rss)
                available.append(psutil.virtual_memory().available)

        monitor = Thread(target=sample, daemon=True)
        monitor.start()
        start = perf_counter()
        try:
            runs = {name: [predict(case, method) for case in cases] for name, cases in datasets.items()}
            regression[method] = predict(r_case, method)
        finally:
            stop.set()
            monitor.join()
        elapsed = perf_counter() - start
        all_rows = [*runs["synthetic_development"], *runs["source_train_pairs"], regression[method]]
        performance[method] = {
            "seconds_including_regression_case": elapsed,
            "latency_seconds_per_case_mean": sum(row["seconds"] for row in all_rows) / len(all_rows),
            "peak_sampled_process_rss_bytes": max(rss), "min_sampled_host_available_bytes": min(available),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "forwards": sum(row["forwards"] for row in all_rows),
            "reused_pairs": sum(row["reuse_count"] for row in all_rows),
        }
        predictions[method] = runs
        metrics[method] = {name: evaluate(rows) for name, rows in runs.items()}
        print(f"{method}: {len(all_rows)} cases, {performance[method]['forwards']} forwards", flush=True)

    original = r["citation_hypothesis"]
    hypothesis = r["verification_hypothesis"]
    variants = {
        "citation_text": original,
        "dosage_only": original.replace("5 mg/d", "5 mg per day"),
        "versus_only": original.replace(" vs ", " versus "),
        "number_spacing_only": original.replace("41 %", "41%").replace("11.3 %", "11.3%"),
        "p_value_spacing_only": original.replace("P= .003", "P = .003"),
        "without_result_parenthetical": hypothesis.split(" (11.3%")[0] + ".",
        "wrong_number_99_percent": hypothesis.replace("41%", "99%"),
    }
    abstract = docs["19878070"]["sentences"]
    ablations = []

    def ablate(name, key, premise, hyp):
        ablations.append({"variant": name, "source_id": key, "premise": premise, "hypothesis": hyp,
                          "pair_tokens": tokens(premise, hyp), **score(premise, hyp, key)})

    for key, _, text, _, _ in r_passages:
        for name, variant in variants.items():
            ablate(name, key, text, variant)
    for name, indices in {
        "shared_sentence_only": [8], "prefix_sentence_6": [6, 8], "prefix_sentence_7": [7, 8],
        "suffix_sentence_9": [8, 9], "suffix_sentence_10": [8, 10],
        "deduplicated_adjacent": [6, 7, 8, 9, 10], "population_context": [1, 8],
    }.items():
        ablate(name, f"19878070:{','.join(map(str, indices))}", " ".join(abstract[i] for i in indices), hypothesis)
    cited = {row["source_id"]: row["probabilities"]["entailment"] for row in ablations if row["variant"] == "citation_text"}
    checks = {}
    for row in regression["full"]["evidence"]:
        key = row["id"]
        expected = r["reported_rounded_reference"][key]
        actual = {metric: row["probabilities"][metric] for metric in ("entailment", "contradiction")}
        actual["citation_entailment"] = cited[key]
        checks[key] = {name: {"actual": value, "reported": expected[name],
                              "delta": value - expected[name],
                              "within_tolerance": abs(value - expected[name]) <= config["reference_absolute_tolerance"]}
                       for name, value in actual.items()}
    by_id = {row["id"]: row["probabilities"] for row in regression["full"]["evidence"]}
    reversal = vote(by_id["12263"]) == "REFUTED" and vote(by_id["12264"]) == "SUPPORTED"
    year_one, year_three = [assemble(abstract[i], 19878070, abstract, [i], bool) for i in (9, 8)]
    timeframe = conflict_diagnostic(
        year_one, year_three,
        {"timeframe": Field("one year", "first year", incompatible_with=frozenset({"three years"}))},
        {"timeframe": Field("three years", "over 3 years")},
    )
    return {
        "environment": {"device": torch.cuda.get_device_name(), "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                        "cuda": torch.version.cuda, "precision": config["precision"],
                        "versions": {key: importlib.metadata.version(key) for key in
                                     ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "psutil")}},
        "config": config, "production_train_thresholds": read("data/thresholds.json"), "setup": setup,
        "predictions": predictions, "metrics": metrics, "performance": performance, "risedronate": regression,
        "risedronate_reference": {"threshold_vote_reversal": reversal, "score_checks": checks,
                                   "absolute_tolerance": config["reference_absolute_tolerance"]},
        "ablations": ablations, "analyst_scope_probes": {"risedronate_first_year_vs_three_years": timeframe},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("phase6_gpu_results.json"))
    args = parser.parse_args()
    verify()
    if args.check_only:
        print("Package and imports verified. No model loaded.")
    else:
        if args.output.exists():
            parser.error("Output exists. Choose a new path.")
        result = run()
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"Saved {args.output.resolve()}")
