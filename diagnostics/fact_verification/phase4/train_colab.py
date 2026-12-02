"""Validate Phase 4 artifacts, or explicitly launch the approved CUDA run."""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path

if __package__:
    from .prepare_dataset import LABELS, norm, read_jsonl, sha
else:
    from prepare_dataset import LABELS, norm, read_jsonl, sha

HERE = Path(__file__).resolve().parent
CONFIG_KEYS = {
    "checkpoint", "revision", "seed", "max_length", "train_batch_size", "eval_batch_size",
    "gradient_accumulation", "epochs", "learning_rate", "weight_decay", "warmup_fraction",
    "early_stopping_patience", "save_total_limit",
}


def validate_config(config):
    import re

    if (config.keys() != CONFIG_KEYS or not isinstance(config["checkpoint"], str) or not config["checkpoint"].strip()
        or not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"])):
        raise ValueError("Training requires a complete configuration and an immutable checkpoint revision.")
    for key in ("seed", "train_batch_size", "eval_batch_size", "gradient_accumulation", "epochs",
                "early_stopping_patience", "save_total_limit"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if type(config["max_length"]) is not int or not 32 <= config["max_length"] <= 512:
        raise ValueError("max_length must be between 32 and 512.")
    for key in ("learning_rate", "weight_decay", "warmup_fraction"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"Invalid {key}.")
    if config["learning_rate"] == 0:
        raise ValueError("Learning rate must be nonzero.")


def load_prepared(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["label_mapping"] != LABELS:
        raise ValueError("Unexpected label mapping.")
    data, pairs = {}, set()
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        if sha(path) != manifest["output_sha256"][path.name]:
            raise ValueError(f"Dataset integrity check failed for {split}.")
        rows = read_jsonl(path)
        if not rows or {row["label"] for row in rows} != LABELS.keys():
            raise ValueError(f"{split} must have all three classes.")
        allowed = set(manifest["assigned_claim_ids"][split])
        for row in rows:
            key = (norm(row["hypothesis"]), norm(row["premise"]))
            coordinates = row["sentence_indices"]
            if (not all(key) or row["split"] != split or row["claim_id"] not in allowed
                or type(row["label_id"]) is not int or LABELS[row["label"]] != row["label_id"]
                or not coordinates or any(type(i) is not int or i < 0 for i in coordinates)
                or coordinates != sorted(set(coordinates)) or type(row["doc_id"]) is not int
                or row["origin"] != ("weak_unrelated_negative" if row["label"] == "neutral"
                                     else "scifact_annotated_evidence_set")
                or key in pairs):
                raise ValueError("Invalid dataset row or duplicate pair.")
            pairs.add(key)
        data[split] = rows
    for key in ("claim_id", "hypothesis"):
        train = {norm(str(row[key])) for row in data["train"]}
        validation = {norm(str(row[key])) for row in data["validation"]}
        if train & validation:
            raise ValueError(f"Cross-split overlap in {key}.")
    return manifest, data


def classification_metrics(prediction):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    gold = prediction.label_ids
    predicted = prediction.predictions.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, predicted, labels=list(LABELS.values()), zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1.mean()),
        **{f"{label}_{metric}": float(scores[index])
           for label, index in LABELS.items()
           for metric, scores in (("precision", precision), ("recall", recall), ("f1", f1))},
    }


def train(cfg, manifest, data, output, resume, *, allow_downloads=False):
    import torch
    from sklearn.metrics import confusion_matrix
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        EarlyStoppingCallback, Trainer, TrainingArguments, set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("Use the Colab GPU runtime for this configuration.")
    set_seed(cfg["seed"])
    output.mkdir(parents=True, exist_ok=True)
    record = output / "run_manifest.json"
    run_metadata = {
        "training_config": cfg, "dataset_manifest": manifest, "gpu": torch.cuda.get_device_name(),
        "package_versions": {name: importlib.metadata.version(name)
                             for name in ("torch", "transformers", "accelerate", "scikit-learn")},
        "class_balance": "ordinary cross-entropy; no weighting or resampling",
    }
    checkpoint = None
    if resume:
        previous = json.loads(record.read_text(encoding="utf-8"))
        for key in ("training_config", "dataset_manifest", "package_versions"):
            if previous[key] != run_metadata[key]:
                raise ValueError(f"Resume {key} differs from original run.")
        checkpoint = get_last_checkpoint(str(output))
        if not checkpoint or not all((Path(checkpoint) / name).is_file()
                                     for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt")):
            raise ValueError("No complete Trainer checkpoint available to resume.")
    elif any(output.iterdir()):
        raise FileExistsError("Choose a new output directory or explicitly resume.")

    load_options = {"revision": cfg["revision"], "local_files_only": not allow_downloads, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], **load_options)
    model = AutoModelForSequenceClassification.from_pretrained(cfg["checkpoint"], use_safetensors=True, **load_options)
    if {str(name).strip().casefold(): int(i) for i, name in model.config.id2label.items()} != LABELS:
        raise ValueError("Checkpoint label order differs from dataset label IDs.")

    def tokenize(row):
        return {**tokenizer(row["premise"], row["hypothesis"], truncation="only_first",
                            max_length=cfg["max_length"]), "labels": row["label_id"]}

    encoded = {split: [tokenize(row) for row in rows] for split, rows in data.items()}
    updates = math.ceil(len(encoded["train"]) / cfg["train_batch_size"] / cfg["gradient_accumulation"])
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    args = TrainingArguments(
        output_dir=str(output), learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["train_batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation"],
        warmup_steps=math.ceil(cfg["warmup_fraction"] * updates * cfg["epochs"]), lr_scheduler_type="linear",
        optim="adamw_torch", gradient_checkpointing=True, fp16=not bf16, bf16=bf16,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="steps", logging_steps=10,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=cfg["save_total_limit"], save_only_model=False, restore_callback_states_from_checkpoint=True,
        seed=cfg["seed"], data_seed=cfg["seed"], dataloader_num_workers=0, report_to="none",
    )
    trainer = Trainer(
        model=model, args=args, processing_class=tokenizer, train_dataset=encoded["train"],
        eval_dataset=encoded["validation"], data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        compute_metrics=classification_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg["early_stopping_patience"])],
    )
    if not resume:
        with record.open("x", encoding="utf-8") as stream:
            json.dump(run_metadata, stream, indent=2)
        before = trainer.predict(encoded["validation"])
        trainer.save_metrics("before_finetuning_validation", before.metrics)
        (output / "before_finetuning_confusion_matrix.json").write_text(
            json.dumps(confusion_matrix(before.label_ids, before.predictions.argmax(-1),
                                        labels=list(LABELS.values())).tolist()), encoding="utf-8",
        )
    training = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_metrics("train", training.metrics)
    result = trainer.predict(encoded["validation"])
    trainer.save_metrics("best_validation", result.metrics)
    trainer.save_model(str(output / "best-model"))
    tokenizer.save_pretrained(output / "best-model")
    (output / "best_validation_details.json").write_text(json.dumps({
        "label_order": list(LABELS),
        "confusion_matrix": confusion_matrix(result.label_ids, result.predictions.argmax(-1),
                                             labels=list(LABELS.values())).tolist(),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": trainer.state.log_history,
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "prepared")
    parser.add_argument("--config", type=Path, default=HERE / "training_config.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-training", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-downloads", action="store_true")
    args = parser.parse_args()
    if (args.resume or args.allow_downloads) and not args.start_training:
        parser.error("--resume and --allow-downloads require --start-training.")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(cfg)
    manifest, dataset = load_prepared(args.dataset)
    if not args.start_training:
        print(f"Preflight passed: {len(dataset['train'])} train, {len(dataset['validation'])} validation pairs.")
        return
    if args.output is None:
        parser.error("--start-training requires an explicit output directory.")
    train(cfg, manifest, dataset, args.output, args.resume, allow_downloads=args.allow_downloads)


if __name__ == "__main__":
    main()
