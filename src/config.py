"""Load validated configuration without initializing models."""

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_EMBEDDING_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULT_RERANKER_MODEL_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
DEFAULT_NLI_MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
BENCHMARK_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BENCHMARK_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, validate_default=True)

    scifact_data_dir: Path = Path("data/scifact/data")
    nli_eval_path: Path = Path("data/scifact/processed/nli_eval_100.csv")
    faiss_index_path: Path = Path("data/scifact_bgem3.faiss")
    chunks_path: Path = Path("data/scifact_chunks.json")
    finetuned_nli_path: Path = Path("data/models/scifact_nli")
    results_dir: Path = Path("results")

    embedding_model_name: str = "BAAI/bge-m3"
    embedding_model_revision: str = Field(
        default=DEFAULT_EMBEDDING_MODEL_REVISION, pattern=r"^[0-9a-f]{40}$"
    )
    embedding_max_seq_length: int = Field(default=256, gt=0)
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_model_revision: str = Field(
        default=DEFAULT_RERANKER_MODEL_REVISION, pattern=r"^[0-9a-f]{40}$"
    )
    use_reranker: bool = True
    local_models_only: bool = False
    cpu_threads: int = Field(default=4, ge=1, le=16)
    contradiction_pair_budget: int = Field(default=24, ge=1, le=64)
    resolve_source_metadata: bool = True
    retrieval_pool_size: Literal[20, 100] = 20
    nli_backend: Literal["zero_shot", "fine_tuned"] = "zero_shot"
    nli_model_name: str = DEFAULT_NLI_MODEL
    nli_model_revision: str = Field(
        default=DEFAULT_NLI_MODEL_REVISION, pattern=r"^[0-9a-f]{40}$"
    )
    support_threshold: float = Field(default=0.75, ge=0, le=1)
    refute_threshold: float = Field(default=0.75, ge=0, le=1)
    contradiction_threshold: float = Field(default=0.85, ge=0, le=1)
    contradiction_mode: Literal["both", "either"] = "both"
    contradiction_similarity_threshold: float = Field(default=0.85, ge=0, le=1)
    citation_entailment_threshold: float = Field(default=0.75, ge=0, le=1)
    relevance_min_sim: float = Field(default=0.60, ge=-1, le=1)
    max_claims: int = Field(default=8, ge=1)

    llm_provider: Literal["ollama", "gemini", "groq"] = "ollama"
    llm_read_timeout_seconds: int = Field(default=25, ge=1)
    ollama_read_timeout_seconds: int = Field(default=120, ge=1)
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    ollama_url: str = "http://127.0.0.1:11434/api/generate"
    ollama_model: str = "qwen2.5:0.5b"
    gemini_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    groq_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)

    @field_validator(
        "scifact_data_dir",
        "nli_eval_path",
        "faiss_index_path",
        "chunks_path",
        "finetuned_nli_path",
        "results_dir",
    )
    @classmethod
    def resolve_repo_path(cls, path: Path) -> Path:
        return (REPO_ROOT / path).resolve()

    @field_validator("retrieval_pool_size", mode="before")
    @classmethod
    def parse_retrieval_pool_size(cls, value: object) -> object:
        if isinstance(value, str):
            return int(value)
        return value

    @field_validator("nli_model_name", mode="before")
    @classmethod
    def default_nli_model_if_blank(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or DEFAULT_NLI_MODEL
        return value

    @field_validator("gemini_api_key", "groq_api_key", mode="before")
    @classmethod
    def blank_optional_value(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


def load_settings() -> Settings:
    """Load repo .env defaults, with process environment taking precedence."""
    values = dotenv_values(REPO_ROOT / ".env", interpolate=False)
    overrides = {}
    for name in Settings.model_fields:
        env_name = name.upper()
        value = os.environ.get(env_name, values.get(env_name))
        if value is not None:
            overrides[name] = value
    return Settings.model_validate(overrides)


def load_benchmark_settings() -> Settings:
    """Apply the saved benchmark reranker and TRAIN cutoffs to graph settings."""
    settings = load_settings()
    path = settings.results_dir / "thresholds.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data["split"] != "train":
            raise ValueError("Expected TRAIN thresholds.")
        for field in ("support_threshold", "refute_threshold"):
            if type(data[field]) not in (int, float):
                raise ValueError("Expected numeric TRAIN thresholds.")
        return Settings.model_validate({
            **dict(settings),
            "reranker_model_name": BENCHMARK_RERANKER,
            "reranker_model_revision": BENCHMARK_RERANKER_REVISION,
            "use_reranker": True,
            "local_models_only": True,
            "support_threshold": data["support_threshold"],
            "refute_threshold": data["refute_threshold"],
        })
    except (OSError, KeyError, TypeError, ValueError):
        raise ValueError("Benchmark profile requires valid TRAIN cutoffs in results/thresholds.json.") from None
