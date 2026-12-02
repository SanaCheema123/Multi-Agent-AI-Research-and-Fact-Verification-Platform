"""CPU zero-shot NLI with evidence-level scores."""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import TYPE_CHECKING

from src.config import Settings, load_settings
from src.inference import count_load, record, reuse
from src.schemas import Evidence, Verdict

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

LOGGER = logging.getLogger(__name__)
MAX_PAIR_TOKENS = 512
LABELS = {"entailment", "contradiction", "neutral"}
LABEL_ALIASES = {
    "entail": "entailment",
    "support": "entailment",
    "supported": "entailment",
    "contradict": "contradiction",
    "refute": "contradiction",
    "refuted": "contradiction",
    "nei": "neutral",
    "not_enough_info": "neutral",
    "not_enough_information": "neutral",
}


@dataclass(frozen=True)
class PairScores:
    logits: dict[str, float]
    probabilities: dict[str, float]


def label_indices(id2label: Mapping[int | str, str]) -> dict[str, int]:
    """Resolve semantic labels from the checkpoint metadata."""
    indices: dict[str, int] = {}
    for index, label in id2label.items():
        key = "_".join(label.strip().casefold().replace("-", " ").split())
        indices[LABEL_ALIASES.get(key, key)] = int(index)
    if len(id2label) != 3 or indices.keys() != LABELS or set(indices.values()) != set(range(3)):
        raise ValueError(
            "NLI config.id2label must map three distinct output indices to "
            f"entailment, contradiction, and neutral. Got {dict(id2label)!r}."
        )
    return indices


def require_zero_shot(settings: Settings) -> None:
    if settings.nli_backend == "fine_tuned":
        path = settings.finetuned_nli_path
        if not path.is_dir():
            raise FileNotFoundError(f"Fine-tuned NLI model directory is missing: {path}")
        raise ValueError("Stage 2 supports NLI_BACKEND=zero_shot only.")


@lru_cache(maxsize=1)
@count_load("nli_model_loads")
def _load_model(
    model_name: str, local_only: bool, revision: str,
) -> tuple["PreTrainedTokenizerBase", "PreTrainedModel", dict[str, int]]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, local_files_only=local_only
    )
    tokenizer.truncation_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, use_safetensors=True, revision=revision, local_files_only=local_only
    ).to(device="cpu").float().eval()
    return tokenizer, model, label_indices(model.config.id2label)


def score_pair(
    claim: str, evidence_text: str, *, settings: Settings, evidence_id: str
) -> PairScores:
    """Use evidence as premise. Trim its right tail and preserve the claim."""
    require_zero_shot(settings)
    if not claim.strip() or not evidence_text.strip():
        raise ValueError(f"Claim and evidence {evidence_id!r} must both contain text.")
    key = (
        settings.nli_model_name, settings.nli_model_revision,
        settings.local_models_only, evidence_text, claim,
    )
    scores = reuse("nli", key, lambda: _infer_pair(claim, evidence_text, settings, evidence_id))
    return PairScores(scores.logits.copy(), scores.probabilities.copy())


def _infer_pair(claim: str, evidence_text: str, settings: Settings, evidence_id: str) -> PairScores:
    import torch

    tokenizer, model, indices = _load_model(
        settings.nli_model_name, settings.local_models_only, settings.nli_model_revision
    )
    max_tokens = min(
        MAX_PAIR_TOKENS, tokenizer.model_max_length, model.config.max_position_embeddings
    )
    encoded = tokenizer(evidence_text, claim, return_tensors="pt", verbose=False)
    original_length = encoded["input_ids"].shape[-1]
    if original_length > max_tokens:
        claim_length = len(tokenizer.encode(claim, add_special_tokens=False, verbose=False))
        if claim_length + tokenizer.num_special_tokens_to_add(pair=True) >= max_tokens:
            raise ValueError(f"Claim is too long to fit with evidence in {max_tokens} NLI tokens.")
        encoded = tokenizer(
            evidence_text, claim, truncation="only_first", max_length=max_tokens, return_tensors="pt"
        )
        LOGGER.warning(
            "Truncated evidence %s from %d to %d pair tokens (claim preserved).",
            evidence_id, original_length, encoded["input_ids"].shape[-1],
        )

    with torch.inference_mode():
        record("nli_forwards")
        logits = model(**encoded).logits[0].float()
        if logits.shape != (3,) or not all(map(isfinite, logits.tolist())):
            raise RuntimeError(f"Expected three finite NLI logits for evidence {evidence_id!r}.")
        probabilities = logits.softmax(dim=0)
    return PairScores(
        logits={label: logits[index].item() for label, index in indices.items()},
        probabilities={label: probabilities[index].item() for label, index in indices.items()},
    )


def decide_verdict(
    scores: Mapping[str, Mapping[str, float]], settings: Settings
) -> Verdict:
    if not scores:
        return "NEI"
    entailment = max(pair["entailment"] for pair in scores.values())
    contradiction = max(pair["contradiction"] for pair in scores.values())
    if entailment >= settings.support_threshold and entailment > contradiction:
        return "SUPPORTED"
    if contradiction >= settings.refute_threshold:
        return "REFUTED"
    return "NEI"


def verify_claim(
    claim: str,
    evidence_list: Sequence[Evidence | dict[str, object]],
    *,
    settings: Settings | None = None,
    on_error: Callable[[str, Exception], None] | None = None,
) -> tuple[Verdict, dict[str, dict[str, float]]]:
    """Return verdict and three-label probabilities keyed by evidence ID."""
    settings = settings or load_settings()
    require_zero_shot(settings)
    if not claim.strip():
        raise ValueError("NLI requires a non-empty claim.")
    scores: dict[str, dict[str, float]] = {}
    seen = set()
    for item in evidence_list:
        evidence = item if isinstance(item, Evidence) else Evidence.model_validate(item)
        if evidence.evidence_id in seen:
            raise ValueError(f"Duplicate evidence ID: {evidence.evidence_id!r}")
        seen.add(evidence.evidence_id)
        try:
            scores[evidence.evidence_id] = score_pair(
                claim, evidence.text, settings=settings, evidence_id=evidence.evidence_id
            ).probabilities
        except Exception as error:
            if on_error is None:
                raise
            on_error(evidence.evidence_id, error)
    return decide_verdict(scores, settings), scores
