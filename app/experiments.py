"""Read-only validation of local and normalized research evaluation artifacts."""

import csv
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from app.data_loaders import E2E_FIELDS, LoadResult, load_json


def summarize(matrix, macro_indices=None):
    total = sum(map(sum, matrix))
    classes = []
    for i, row in enumerate(matrix):
        tp = row[i]
        actual = sum(row)
        predicted = sum(other[i] for other in matrix)
        classes.append({"precision": tp / predicted if predicted else 0.0,
                        "recall": tp / actual if actual else 0.0,
                        "f1": 2 * tp / (actual + predicted) if actual + predicted else 0.0,
                        "support": actual})
    averaged = classes if macro_indices is None else [classes[i] for i in macro_indices]
    return total, sum(matrix[i][i] for i in range(len(matrix))) / total, sum(
        row["f1"] for row in averaged) / len(averaged), classes


def prediction_matrix(path, labels):
    indices = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if not {"gold_verdict", "predicted_verdict"} <= set(rows.fieldnames or []):
            raise ValueError("Missing prediction label columns.")
        for row in rows:
            if None in row or any(row[key] not in indices for key in ("gold_verdict", "predicted_verdict")):
                raise ValueError("Invalid prediction label.")
            matrix[indices[row["gold_verdict"]]][indices[row["predicted_verdict"]]] += 1
    return matrix


def validate_metrics(matrix, n, accuracy, macro_f1, macro_indices=None):
    if sum(map(sum, matrix)) != n or n <= 0:
        raise ValueError("Confusion matrix total differs from sample count.")
    _, computed_accuracy, computed_f1, classes = summarize(matrix, macro_indices)
    for reported, computed in ((accuracy, computed_accuracy), (macro_f1, computed_f1)):
        if reported is not None and (not 0 <= reported <= 1 or abs(reported - computed) > .00005):
            raise ValueError("Reported metrics disagree with the confusion matrix.")
    return classes


class Epoch(BaseModel):
    epoch: float = Field(ge=0, allow_inf_nan=False)
    train_loss: float | None = Field(None, ge=0, allow_inf_nan=False)
    validation_loss: float | None = Field(None, ge=0, allow_inf_nan=False)
    train_accuracy: float | None = Field(None, ge=0, le=1)
    validation_accuracy: float | None = Field(None, ge=0, le=1)


def load_epoch_history(log):
    """Read the trainer's recorded loss and validation points, excluding its run summary."""
    epochs = {}
    previous_step = 0
    for row in log:
        step = row["step"]
        if type(step) is not int or step < previous_step:
            raise ValueError("Invalid training log step.")
        previous_step = step
        fields = {target: row[source] for source, target in (
            ("loss", "train_loss"), ("eval_loss", "validation_loss"),
            ("eval_accuracy", "validation_accuracy"),
        ) if source in row}
        if fields:
            epoch = row["epoch"]
            point = epochs.setdefault(epoch, {})
            if point.keys() & fields.keys():
                raise ValueError("Duplicate training log measurement.")
            point.update(fields)
    return [Epoch(epoch=epoch, **fields) for epoch, fields in sorted(epochs.items())]


class Experiment(BaseModel):
    schema_version: Literal[1]
    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    split: str = Field(min_length=1)
    condition: Literal["internal_validation", "external_gold", "non_shared_gold", "strict_gold",
                       "retrieved", "challenge", "fusion"]
    retrieval: str = Field(min_length=1)
    aggregation: str = Field(min_length=1)
    source_files: list[str] = Field(min_length=1)
    n: int = Field(gt=0, strict=True)
    labels: list[Literal["SUPPORTED", "REFUTED", "NEI"]] = Field(min_length=2, max_length=3)
    accuracy: float | None = Field(None, ge=0, le=1, strict=True)
    macro_f1: float | None = Field(None, ge=0, le=1, strict=True)
    macro_labels: list[str] | None = Field(None, min_length=1)
    matrix: list[list[Annotated[int, Field(strict=True, ge=0)]]] | None = None
    predictions: str | None = None
    epochs: list[Epoch] = Field(default_factory=list)
    hit_at_5: float | None = Field(None, ge=0, le=1)
    mrr_at_5: float | None = Field(None, ge=0, le=1)

    @property
    def macro_indices(self):
        return None if self.macro_labels is None else [self.labels.index(label) for label in self.macro_labels]

    @model_validator(mode="after")
    def check_consistency(self):
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Duplicate labels.")
        if self.macro_labels is not None and len(set(self.macro_labels)) != len(self.macro_labels):
            raise ValueError("Duplicate macro labels.")
        if self.matrix is not None:
            if len(self.matrix) != len(self.labels) or any(
                len(row) != len(self.labels) or any(value < 0 for value in row) for row in self.matrix
            ):
                raise ValueError("Invalid confusion matrix dimensions or counts.")
            validate_metrics(self.matrix, self.n, self.accuracy, self.macro_f1, self.macro_indices)
        if len({row.epoch for row in self.epochs}) != len(self.epochs):
            raise ValueError("Duplicate training epoch.")
        return self


def load_experiment(path: Path) -> LoadResult[dict]:
    def artifact(name):
        file = (path.parent / name).resolve()
        if not file.is_relative_to(path.parent.resolve()) or not file.is_file():
            raise ValueError("A referenced artifact is missing or outside the experiment directory.")
        return file

    try:
        if path.stat().st_size > 2 * 1024**2:
            raise ValueError("Manifest exceeds 2 MiB.")
        experiment = Experiment.model_validate_json(path.read_bytes())
        for name in experiment.source_files:
            artifact(name)
        matrix = experiment.matrix
        status = "Recorded metrics; independent prediction check unavailable"
        if experiment.predictions:
            computed = prediction_matrix(artifact(experiment.predictions), experiment.labels)
            if matrix is not None and computed != matrix:
                raise ValueError("Predictions disagree with the confusion matrix.")
            matrix = computed
            status = "Metrics recomputed from predictions"
        elif matrix is not None:
            status = "Metrics recomputed from recorded confusion matrix"
        classes = validate_metrics(matrix, experiment.n, experiment.accuracy, experiment.macro_f1,
                                   experiment.macro_indices) if matrix is not None else None
        output = experiment.model_dump()
        if matrix is not None:
            _, output["accuracy"], output["macro_f1"], _ = summarize(matrix, experiment.macro_indices)
            averaged = classes if experiment.macro_indices is None else [classes[i] for i in experiment.macro_indices]
            for metric in ("precision", "recall"):
                output[f"macro_{metric}"] = sum(row[metric] for row in averaged) / len(averaged)
        return LoadResult(data={**output, "matrix": matrix, "classes": classes, "status": status})
    except FileNotFoundError:
        return LoadResult(error=f"{path.name} is missing.")
    except (ValueError, OSError, csv.Error, TypeError):
        return LoadResult(error=f"{path.name} is incomplete or inconsistent. Check schema, source files, labels, and metrics.")


def load_production(path: Path) -> LoadResult[dict]:
    result = load_json(path, E2E_FIELDS)
    if result.data is None:
        return result
    d = result.data
    try:
        labels = d["confusion_matrix_labels"]
        matrix = d["confusion_matrix"]
        classes = validate_metrics(matrix, d["evaluated_claims"], d["accuracy"], d["macro_f1"])
        low, high = d["accuracy_wilson_95_ci"]
        if not 0 <= low <= d["accuracy"] <= high <= 1:
            raise ValueError("Invalid interval.")
        if any(abs(d["per_class"][label][metric] - classes[i][metric]) > .00005
               for i, label in enumerate(labels) for metric in ("precision", "recall", "f1")):
            raise ValueError("Per-class metrics disagree.")
        if any(d["per_class"][label].get("support", classes[i]["support"]) != classes[i]["support"]
               for i, label in enumerate(labels)):
            raise ValueError("Per-class counts disagree.")
        if d.get("retrieval_hit_rate") is not None:
            hits, eligible = d.get("retrieval_hits"), d.get("claims_with_gold")
            if (type(hits) is not int or type(eligible) is not int
                    or not 0 <= hits <= eligible <= d["evaluated_claims"] or eligible == 0
                    or not 0 <= d["retrieval_hit_rate"] <= 1
                    or abs(d["retrieval_hit_rate"] - hits / eligible) > .00005):
                raise ValueError("Retrieval hit rate disagrees with counts.")
        predictions = path.with_name(f"{path.stem}_predictions.csv")
        if predictions.is_file():
            if prediction_matrix(predictions, labels) != matrix:
                raise ValueError("Predictions disagree with the confusion matrix.")
            status = "Recomputed from saved predictions"
        else:
            status = "Recomputed from saved confusion matrix; predictions unavailable"
        return LoadResult(data={**d, "verification_status": status})
    except (ValueError, OSError, csv.Error, TypeError):
        return LoadResult(error=f"{path.name} has inconsistent metrics, counts, or prediction labels.")
