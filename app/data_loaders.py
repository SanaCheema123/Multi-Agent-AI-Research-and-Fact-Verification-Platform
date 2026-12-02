"""Read evaluation artifacts and check prerequisites without importing the UI."""

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar
from urllib.parse import urlsplit

from src.config import load_benchmark_settings
from src.retrieval.search import _load_artifacts

T = TypeVar("T")
VERDICTS = ("SUPPORTED", "REFUTED", "NEI")
RETRIEVAL_METRICS = ("recall@5", "recall@10", "recall@20", "mrr")
GOLD_METHODS = ("binary_logit_argmax", "thresholded")


@dataclass(frozen=True)
class LoadResult(Generic[T]):
    data: T | None = None
    error: str | None = None


@dataclass(frozen=True)
class Readiness:
    provider: str
    provider_issue: str | None
    blockers: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _cached_model(
    model: str,
    revision: str,
    *,
    safetensors: bool = False,
    sentence_transformer: bool = False,
) -> bool:
    from huggingface_hub import try_to_load_from_cache

    directory = Path(model)
    local = directory.is_dir()

    def cached_file(name: str) -> Path | None:
        file = directory / name
        if not local:
            cached = try_to_load_from_cache(model, name, revision=revision)
            if not isinstance(cached, str):
                return None
            file = Path(cached)
        return file if file.is_file() and file.stat().st_size > 0 else None

    def has_weights(name: str) -> bool:
        if cached_file(name):
            return True
        index = cached_file(f"{name}.index.json")
        if index is None:
            return False
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        return isinstance(weight_map, dict) and bool(weight_map) and all(
            isinstance(shard, str) and cached_file(shard) for shard in set(weight_map.values())
        )

    config_file = cached_file("config.json")
    weights = ("model.safetensors",) if safetensors else ("model.safetensors", "pytorch_model.bin")
    tokenizers = ("tokenizer.json", "vocab.txt", "spm.model", "sentencepiece.bpe.model")
    return (config_file is not None
            and isinstance(json.loads(config_file.read_text(encoding="utf-8")), dict)
            and any(map(has_weights, weights))
            and any(map(cached_file, tokenizers))
            and (not sentence_transformer or cached_file("modules.json") is not None))


def startup_checks() -> Readiness:
    """Check the graph profile and cached artifacts without contacting any provider."""
    try:
        settings = load_benchmark_settings()
    except Exception:
        return Readiness("unavailable", None, (
            "Configuration failed. Check app settings and the valid TRAIN cutoffs in thresholds.json.",
        ))

    provider = settings.llm_provider
    issue = None
    if provider == "gemini" and settings.gemini_api_key is None:
        issue = "Set GEMINI_API_KEY to use Gemini."
    elif provider == "groq" and settings.groq_api_key is None:
        issue = "Set GROQ_API_KEY to use Groq."
    elif provider == "ollama":
        try:
            url = urlsplit(settings.ollama_url)
            valid = url.scheme in {"http", "https"} and bool(url.hostname and url.port != 0)
        except ValueError:
            valid = False
        if not valid:
            issue = "Set a valid HTTP Ollama endpoint."
    if not getattr(settings, f"{provider}_model").strip():
        issue = f"Configure a model for {provider.title()}."

    blockers = []
    warnings = []
    try:
        _load_artifacts(settings.faiss_index_path, settings.chunks_path)
    except Exception as error:
        blockers.append(f"FAISS index or SciFact metadata could not be validated ({type(error).__name__}).")
    if (settings.embedding_model_name, settings.embedding_max_seq_length) != ("BAAI/bge-m3", 256):
        blockers.append("The SciFact index requires BGE-M3 with a 256-token sequence limit.")
    if settings.nli_backend != "zero_shot":
        blockers.append("The website requires the zero-shot NLI backend.")
    for label, model, revision, options, issues in (
        ("BGE-M3", settings.embedding_model_name, settings.embedding_model_revision,
         {"sentence_transformer": True}, blockers),
        ("DeBERTa", settings.nli_model_name, settings.nli_model_revision,
         {"safetensors": True}, blockers),
        ("MiniLM reranker", settings.reranker_model_name, settings.reranker_model_revision,
         {}, warnings),
    ):
        try:
            cached = _cached_model(model, revision, **options)
        except Exception:
            cached = False
        if not cached:
            suffix = " FAISS order will be used if reranking fails." if issues is warnings else ""
            issues.append(f"{label} model files are missing or unreadable in the local cache.{suffix}")
    return Readiness(provider, issue, tuple(blockers), tuple(warnings))


def _number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _proportion(value: object) -> bool:
    return _number(value) and 0 <= value <= 1


def _ci(value: object) -> bool:
    return (isinstance(value, list) and len(value) == 2 and all(map(_proportion, value))
            and value[0] <= value[1])


def _matrix(value: object) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(
        isinstance(row, list) and len(row) == 3 and all(map(_count, row)) for row in value
    )


RETRIEVAL_FIELDS = {"evaluated_claims": _count, **dict.fromkeys(RETRIEVAL_METRICS, _proportion)}
GOLD_FIELDS = {
    "evaluated_pairs": _count,
    **dict.fromkeys(GOLD_METHODS, {
        "accuracy": _proportion, "accuracy_wilson_95_ci": _ci,
        "macro_f1_support_contradict": _proportion, "nei_predictions": _count,
    }),
}
E2E_FIELDS = {
    "evaluated_claims": _count, "accuracy": _proportion, "accuracy_wilson_95_ci": _ci,
    "macro_f1": _proportion, "support_threshold": _proportion, "refute_threshold": _proportion,
    "per_class": dict.fromkeys(VERDICTS, dict.fromkeys(("precision", "recall", "f1"), _proportion)),
    "confusion_matrix": _matrix,
    "confusion_matrix_labels": lambda value: (
        isinstance(value, list) and sorted(map(str, value)) == sorted(VERDICTS)
    ),
}


def _invalid_field(data: dict, fields: dict, prefix: str = "") -> str | None:
    for key, validate in fields.items():
        name = f"{prefix}{key}"
        if key not in data:
            return f"missing key {name}"
        value = data[key]
        if isinstance(validate, dict):
            if not isinstance(value, dict):
                return f"invalid object {name}"
            error = _invalid_field(value, validate, f"{name}.")
            if error:
                return error
        elif not validate(value):
            return f"invalid value for {name}"
    return None


def load_json(path: Path, fields: dict) -> LoadResult[dict]:
    try:
        content = path.read_text(encoding="utf-8-sig")
        if not content.strip():
            return LoadResult(error=f"{path.name} is empty.")
        data = json.loads(content)
    except FileNotFoundError:
        return LoadResult(error=f"{path.name} not found.")
    except (ValueError, RecursionError):
        return LoadResult(error=f"{path.name} contains malformed JSON.")
    except OSError:
        return LoadResult(error=f"{path.name} could not be read.")
    if not isinstance(data, dict):
        return LoadResult(error=f"{path.name} must contain a JSON object.")
    error = _invalid_field(data, fields)
    return LoadResult(error=f"{path.name}: {error}.") if error else LoadResult(data=data)


def list_e2e_runs(results_dir: Path) -> list[Path]:
    return sorted(path for path in results_dir.glob("e2e_*.json") if path.is_file())


def load_predictions(path: Path) -> LoadResult[list[dict]]:
    """Count validated predictions without loading serialized evidence into the UI."""
    columns = {"Actual": "gold_verdict", "Predicted": "predicted_verdict"}
    counts = {series: Counter() for series in columns}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not reader.fieldnames:
                return LoadResult(error=f"{path.name} is empty.")
            missing = sorted(set(columns.values()) - set(reader.fieldnames))
            if missing:
                return LoadResult(error=f"{path.name} is missing columns: {', '.join(missing)}.")
            for row in reader:
                if None in row or any(row[column] not in VERDICTS for column in columns.values()):
                    return LoadResult(error=f"{path.name} has an invalid prediction on line {reader.line_num}.")
                for series, column in columns.items():
                    counts[series][row[column]] += 1
    except FileNotFoundError:
        return LoadResult(error=f"{path.name} not found.")
    except (OSError, csv.Error, UnicodeError):
        return LoadResult(error=f"{path.name} could not be read as CSV.")
    if not counts["Actual"]:
        return LoadResult(error=f"{path.name} has no prediction rows.")
    return LoadResult(data=[
        {"Verdict": verdict, "Series": series, "Count": tally[verdict]}
        for series, tally in counts.items() for verdict in VERDICTS
    ])
