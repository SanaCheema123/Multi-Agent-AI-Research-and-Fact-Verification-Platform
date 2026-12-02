"""Verify one claim against retrieved SciFact evidence."""

from uuid import uuid4

from src.config import Settings, load_settings
from src.retrieval.search import rerank, search
from src.schemas import VERDICT_SCORE_LABEL, ClaimResult, Evidence
from src.verification.nli import require_zero_shot, verify_claim

EVIDENCE_LIMIT = 5
VERDICT_LABEL = VERDICT_SCORE_LABEL


def verify_one_claim(
    claim_text: str, claim_id: str | int | None = None, *, settings: Settings | None = None,
    allow_partial: bool = False,
) -> ClaimResult:
    """Return the verdict and trace for the final evidence supplied to NLI."""
    claim_text = claim_text.strip()
    if not claim_text:
        raise ValueError("Claim text must not be empty.")
    settings = settings or load_settings()
    require_zero_shot(settings)
    errors = []
    try:
        candidates = search(claim_text, k=settings.retrieval_pool_size, settings=settings)
    except Exception as error:
        if not allow_partial:
            raise
        errors.append(f"Retrieval failed ({type(error).__name__}).")
        candidates = []
    try:
        ranked = rerank(claim_text, candidates, top_n=EVIDENCE_LIMIT, settings=settings)
    except Exception as error:
        if not allow_partial:
            raise
        ranked = candidates[:EVIDENCE_LIMIT]
        errors.append(f"Reranking failed ({type(error).__name__}). Used FAISS order.")
    evidence = [Evidence.model_validate(item) for item in ranked]

    def passage_error(evidence_id: str, error: Exception) -> None:
        errors.append(f"Passage {evidence_id} failed ({type(error).__name__}).")

    options = {"on_error": passage_error} if allow_partial else {}
    verdict, scores = verify_claim(claim_text, evidence, settings=settings, **options)
    status = "completed"
    reason = "No evidence was retrieved." if not evidence else None
    if errors:
        status = "partial" if scores else "failed"
        reason = "Verdict is provisional because processing was incomplete."
        if verdict == "NEI" or not scores:
            verdict = None
            reason = "Verification was incomplete and could not establish a verdict."
    elif verdict == "NEI" and evidence:
        reason = "The scored evidence did not meet the verdict thresholds."
    confidence = max((pair[VERDICT_LABEL[verdict]] for pair in scores.values()), default=0.0) if verdict else 0.0
    return ClaimResult(
        claim_id=str(uuid4() if claim_id is None else claim_id),
        claim_text=claim_text,
        evidence=evidence,
        verdict=verdict,
        confidence=confidence,
        nli_scores=scores,
        nli_model_name=settings.nli_model_name,
        status=status,
        reason=reason,
        processing_errors=errors,
    )
