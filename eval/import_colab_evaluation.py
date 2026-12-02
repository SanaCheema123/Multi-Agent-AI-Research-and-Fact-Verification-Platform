"""Validate and normalize the original Configuration A ZIP without editing its contents."""

import csv
import hashlib
import io
import json
import math
import stat
import tempfile
from pathlib import Path
from zipfile import ZipFile

from app.experiments import Experiment, load_experiment, load_epoch_history, summarize

RUN = "run-02/"
EXT = "external_evaluation/"
FILES = {
    RUN + name + ".json" for name in (
        "before_finetuning_validation_results", "before_finetuning_confusion_matrix",
        "best_validation_results", "best_validation_details", "train_results", "run_manifest",
    )
} | {
    EXT + name + ".json" for name in (
        "pretrained_predictions", "fine_tuned_predictions", "pretrained_claim_verdicts",
        "fine_tuned_claim_verdicts", "dual_model_fusion_predictions", "retrieval_results_top5",
        "aggregation_config", "dual_model_fusion_config",
    )
} | {EXT + "external_model_comparison.csv", EXT + "three_class_model_comparison.csv"}
MAPPING = {"entailment": "SUPPORTED", "neutral": "NEI", "contradiction": "REFUTED"}
LABELS = list(MAPPING.values())
GOLD_MACRO = ["SUPPORTED", "REFUTED"]


def require(condition, context):
    if not condition:
        raise ValueError(f"Invalid artifact data: {context}")


def read_archive(path):
    require(path.stat().st_size == 218690, "archive size")
    with ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) == len(FILES) and {item.filename for item in members} == FILES,
                "archive inventory")
        require(all(stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG)
                    and 0 < item.file_size <= 10 * 1024**2 for item in members), "archive entry type or size")
        require(archive.testzip() is None, "archive CRC")
        return {item.filename: archive.read(item) for item in members}


def parse(raw):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON property")
        return result

    return json.loads(raw, object_pairs_hook=unique, parse_constant=lambda _: require(False, "JSON number"))


def comparison(raw, fields, keys):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    require(reader.fieldnames == fields, "comparison CSV header")
    table = {}
    for row in reader:
        require(None not in row and all(value is not None for value in row.values()), "comparison CSV row")
        key = tuple(row[name] for name in keys)
        require(key not in table, "duplicate comparison row")
        table[key] = [float(row[name]) for name in fields if name not in keys]
        require(all(math.isfinite(value) and value >= 0 for value in table[key]), "comparison CSV value")
    return table


def check_fields(row, fields, context):
    require(isinstance(row, dict) and all(type(row.get(key)) in types for key, types in fields.items()), context)


def check_scores(row, keys):
    require(all(type(row.get(key)) in (int, float) and 0 <= row[key] <= 1 for key in keys), "score range")


def metrics(rows, actual, macro_labels=None):
    matrix = [[0] * 3 for _ in LABELS]
    for row in rows:
        require(row[actual] in MAPPING and row["predicted"] in MAPPING, "prediction labels")
        matrix[LABELS.index(MAPPING[row[actual]])][LABELS.index(MAPPING[row["predicted"]])] += 1
    indices = [LABELS.index(label) for label in macro_labels] if macro_labels else None
    n, accuracy, f1, classes = summarize(matrix, indices)
    return dict(n=n, accuracy=accuracy, macro_f1=f1, matrix=matrix), classes


def near(actual, expected, context, tolerance=.000001):
    require(len(actual) == len(expected) and all(abs(a - b) <= tolerance for a, b in zip(actual, expected)),
            context)


def normalize(raw, dest):
    data = {name: parse(blob) for name, blob in raw.items() if name.endswith(".json")}
    external_csv = EXT + "external_model_comparison.csv"
    retrieved_csv = EXT + "three_class_model_comparison.csv"
    gold = comparison(raw[external_csv], ["Model", "Subset", "Samples", "Accuracy (%)",
                                           "Macro-F1 (%)", "Neutral predictions"], ["Model", "Subset"])
    retrieved = comparison(raw[retrieved_csv], [
        "Model", "Claims", "Accuracy (%)", "Macro-F1 (%)", "Balanced Accuracy (%)",
        "Support Recall (%)", "Neutral Recall (%)", "Contradiction Recall (%)",
        "False Support", "False Refute", "Conflicts",
    ], ["Model"])
    manifests = {}

    def add(key, model, name, condition, split, sources, values, *, rows=None, actual="actual", **extra):
        if rows is not None:
            prediction = f"normalized/{key}.csv"
            with (dest / prediction).open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["gold_verdict", "predicted_verdict"])
                writer.writerows((MAPPING[row[actual]], MAPPING[row["predicted"]]) for row in rows)
            extra["predictions"] = prediction
        experiment = Experiment(schema_version=1, name=f"{name} / {model}", model=model, condition=condition,
                                dataset="SciFact", split=split, labels=LABELS, source_files=sources,
                                retrieval=extra.pop("retrieval", "None / supplied evidence"),
                                aggregation=extra.pop("aggregation", "Pair classification"), **values, **extra)
        path = dest / f"{key}.experiment.json"
        path.write_text(experiment.model_dump_json(indent=2) + "\n", encoding="utf-8")
        require(load_experiment(path).error is None, key)
        manifests[key] = path.name

    manifest = RUN + "run_manifest.json"
    details = RUN + "best_validation_details.json"
    training = RUN + "train_results.json"
    dataset = data[manifest]["dataset_manifest"]
    require(dataset["label_mapping"] == {label: i for i, label in enumerate(MAPPING)}, "run label mapping")
    require(data[details]["label_order"] == list(MAPPING), "validation matrix order")
    validation = dataset["datasets"]["validation"]
    require(sum(validation["classes"].values()) == validation["pairs"], "validation class counts")
    train = data[training]
    check_fields(train, {key: (float, int) for key in ("epoch", "total_flos", "train_loss", "train_runtime",
                                                       "train_samples_per_second", "train_steps_per_second")},
                 "training summary")
    require(all(math.isfinite(value) and value >= 0 for value in train.values()), "training summary values")
    history = load_epoch_history(data[details]["log_history"])
    require(history[-1].epoch == train["epoch"] and
            data[details]["log_history"][-1]["train_loss"] == train["train_loss"], "training completion")

    aggregation_file = EXT + "aggregation_config.json"
    fusion_file = EXT + "dual_model_fusion_config.json"
    aggregation, fusion = data[aggregation_file], data[fusion_file]
    for config in (aggregation, fusion):
        check_fields(config, {"aggregation": (str,), "conflict_policy": (str,)}, "aggregation configuration")
        require((config["aggregation"], config["conflict_policy"]) ==
                ("maximum_probability", "higher_probability"), "evaluation aggregation policy")
    check_scores(aggregation, ("support_threshold", "contradiction_threshold"))
    check_scores(fusion, ("pretrained_weight", "finetuned_weight", "threshold"))
    require(math.isclose(fusion["pretrained_weight"] + fusion["finetuned_weight"], 1), "fusion weights")
    require(aggregation["retrieval"] == "TF-IDF" and aggregation["top_k"] == 5, "retrieval configuration")
    retrieval_file = EXT + "retrieval_results_top5.json"
    retrieval = data[retrieval_file]
    retrieved_claims = {}
    ranks = []
    for row in retrieval:
        check_fields(row, {"claim_id": (int,), "claim": (str,), "label": (str,), "gold_documents": (list,),
                           "retrieved_documents": (list,), "gold_document_found": (bool,)}, retrieval_file)
        require(row["claim_id"] not in retrieved_claims and row["label"] in MAPPING, "retrieval claim key")
        docs = row["retrieved_documents"]
        gold_docs = row["gold_documents"]
        require(all(isinstance(doc, str) for doc in gold_docs) and
                (row["label"] == "neutral") == (not gold_docs), "gold retrieval documents")
        for doc in docs:
            check_fields(doc, {"doc_id": (str,), "score": (int, float), "rank": (int,)}, retrieval_file)
            check_scores(doc, ("score",))
        require([doc["rank"] for doc in docs] == list(range(1, 6))
                and len({doc["doc_id"] for doc in docs}) == 5, "top-five ranking")
        rank = next((doc["rank"] for doc in docs if doc["doc_id"] in gold_docs), 0)
        require(bool(rank) == row["gold_document_found"], "retrieval hit flag")
        if gold_docs:
            ranks.append(rank)
        retrieved_claims[row["claim_id"]] = row
    hits = sum(bool(rank) for rank in ranks)
    hit_rate = hits / len(ranks)
    mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)

    def check_claims(rows, source, fused=False):
        seen = set()
        for row in rows:
            check_fields(row, {"claim_id": (int,), "actual": (str,), "predicted": (str,),
                               "conflict" if fused else "conflicting_evidence": (bool,)}, source)
            check_scores(row, ("support_score", "contradiction_score"))
            original = retrieved_claims[row["claim_id"]]
            require(row["claim_id"] not in seen and original["label"] == row["actual"], "retrieved claim alignment")
            if not fused:
                require(original["claim"] == row["claim"] and
                        original["gold_document_found"] is row["gold_document_found"], "retrieved hit alignment")
            seen.add(row["claim_id"])
        require(seen == retrieved_claims.keys(), "retrieved claim coverage")

    pair_keys = None
    for slug, model in (("pretrained", "Pretrained"), ("fine_tuned", "Fine-tuned")):
        pretrained = slug == "pretrained"
        summary = RUN + ("before_finetuning_validation_results.json" if pretrained else "best_validation_results.json")
        matrix_file = RUN + "before_finetuning_confusion_matrix.json" if pretrained else details
        matrix = data[matrix_file] if pretrained else data[matrix_file]["confusion_matrix"]
        reported = data[summary]
        values = dict(n=validation["pairs"], matrix=matrix,
                      accuracy=reported["test_accuracy"], macro_f1=reported["test_macro_f1"])
        Experiment(schema_version=1, name=model, model=model, dataset="SciFact", split="internal",
                   condition="internal_validation", retrieval="none", aggregation="pair", labels=LABELS,
                   source_files=[summary], **values)
        _, _, _, classes = summarize(matrix)
        for label, scores in zip(MAPPING, classes):
            require(scores["support"] == validation["classes"][label], "internal class support")
            for metric in ("precision", "recall", "f1"):
                near([scores[metric]], [reported[f"test_{label}_{metric}"]], "internal " + metric)
        add(f"internal-{slug}", model, "Internal validation", "internal_validation", "Internal validation pairs",
            list(dict.fromkeys([summary, matrix_file, manifest, details] + ([] if pretrained else [training]))),
            values, epochs=[] if pretrained else history)

        pair_file = EXT + slug + "_predictions.json"
        pairs = data[pair_file]
        for row in pairs:
            check_fields(row, {"claim_id": (int,), "doc_id": (str,), "claim": (str,), "evidence": (str,),
                               "label": (str,), "predicted": (str,), "sentence_ids": (list,),
                               "shared_training_document": (bool,), "near_duplicate_flag": (bool,),
                               "probabilities": (dict,)}, pair_file)
            probs = row["probabilities"]
            check_scores(probs, MAPPING)
            check_scores(row, ("confidence",))
            require(set(probs) == MAPPING.keys() and all(type(i) is int and i >= 0 for i in row["sentence_ids"])
                    and row["label"] in ("entailment", "contradiction"), "gold pair labels or evidence")
            near([sum(probs.values()), probs[row["predicted"]]], [1, row["confidence"]], "pair probabilities")
            require(probs[row["predicted"]] == max(probs.values()), "pair prediction")
        keys = {(row["claim_id"], row["doc_id"], tuple(row["sentence_ids"]), row["label"], row["claim"],
                 row["evidence"], row["shared_training_document"], row["near_duplicate_flag"]) for row in pairs}
        require(len(keys) == len(pairs) and (pair_keys is None or pair_keys == keys), "gold pair alignment")
        pair_keys = keys
        for condition, name, subset in (
            ("external_gold", "All gold pairs", pairs),
            ("non_shared_gold", "Non-shared documents", [r for r in pairs if not r["shared_training_document"]]),
            (None, "Non-flagged claims", [r for r in pairs if not r["near_duplicate_flag"]]),
            ("strict_gold", "Strict subset", [r for r in pairs if not (r["shared_training_document"]
                                                                     or r["near_duplicate_flag"])]),
        ):
            values, _ = metrics(subset, "label", GOLD_MACRO)
            near([values["n"], values["accuracy"] * 100, values["macro_f1"] * 100,
                  sum(r["predicted"] == "neutral" for r in subset)], gold.pop((model, name)), name, .005001)
            if condition:
                add(f"{condition}-{slug}", model, name, condition, "External development pairs",
                    [pair_file, external_csv], values, rows=subset, actual="label", macro_labels=GOLD_MACRO)

        claim_file = EXT + slug + "_claim_verdicts.json"
        claims = data[claim_file]
        check_claims(claims, claim_file)
        values, classes = metrics(claims, "actual")
        recalls = [item["recall"] * 100 for item in classes]
        near([values["n"], values["accuracy"] * 100, values["macro_f1"] * 100, sum(recalls) / 3, *recalls,
              values["matrix"][1][0], values["matrix"][1][2], sum(row["conflicting_evidence"] for row in claims)],
             retrieved.pop((model,)), "retrieved comparison", .005001)
        add(f"retrieved-{slug}", model, "Retrieved evidence", "retrieved", "External development claims",
            [claim_file, retrieved_csv, retrieval_file, aggregation_file], values, rows=claims,
            retrieval=aggregation["retrieval"], aggregation=aggregation["aggregation"], hit_at_5=hit_rate, mrr_at_5=mrr)

    fusion_predictions = EXT + "dual_model_fusion_predictions.json"
    claims = data[fusion_predictions]
    check_claims(claims, fusion_predictions, fused=True)
    values, _ = metrics(claims, "actual")
    add("retrieved-fusion", "Dual-model fusion", "Retrieved evidence", "fusion", "External development claims",
        [fusion_predictions, fusion_file, retrieval_file], values, rows=claims, retrieval=aggregation["retrieval"],
        aggregation=fusion["aggregation"], hit_at_5=hit_rate, mrr_at_5=mrr)
    require(not gold and not retrieved, "unexpected comparison rows")
    return {"manifests": manifests, "retrieval": {"eligible_claims": len(ranks), "hits": hits,
                                                "hit_at_5": hit_rate, "mrr_at_5": mrr}}


def import_archive(archive, destination):
    raw = read_archive(archive)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        dest = Path(staging) / "experiments"
        for folder in ("run-02", "external_evaluation", "normalized"):
            (dest / folder).mkdir(parents=True)
        for name, blob in raw.items():
            (dest / name).write_bytes(blob)
        report = normalize(raw, dest)
        report["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        report["files"] = {name: {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                           for name, blob in sorted(raw.items())}
        (dest / "import-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        dest.rename(destination)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    import_archive(root / "config-a-evaluation-artifacts.zip", root / "results" / "experiments")
