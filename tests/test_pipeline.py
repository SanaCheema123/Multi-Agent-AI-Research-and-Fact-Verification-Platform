"""Check that the single-claim pipeline preserves the verification trace."""

from unittest.mock import patch

from src.config import Settings
from src.pipeline import verify_one_claim
from src.schemas import ClaimResult, Evidence


def test_pipeline_result_preserves_evidence_and_scores() -> None:
    settings = Settings(retrieval_pool_size=100)
    claim = "Example claim."
    retrieved = {
        "evidence_id": "chunk_8",
        "chunk_id": 8,
        "doc_id": 12,
        "title": "Example study",
        "sent_start": 2,
        "text": "Example evidence.",
        "retrieval_score": 0.76,
    }
    ranked = {**retrieved, "rerank_score": 0.95}
    scores = {"chunk_8": {"entailment": 0.8, "contradiction": 0.1, "neutral": 0.1}}
    with (
        patch("src.pipeline.search", return_value=[retrieved]) as search,
        patch("src.pipeline.rerank", return_value=[ranked]) as rerank,
        patch("src.pipeline.verify_claim", return_value=("SUPPORTED", scores)) as verify,
    ):
        result = verify_one_claim(claim, claim_id=42, settings=settings)

    search.assert_called_once_with(claim, k=100, settings=settings)
    rerank.assert_called_once_with(claim, [retrieved], top_n=5, settings=settings)
    verify.assert_called_once_with(claim, [Evidence.model_validate(ranked)], settings=settings)
    assert ClaimResult.model_validate_json(result.model_dump_json()) == result
    assert result.claim_id == "42"
    assert result.evidence[0].model_dump(exclude={"sent_end"}) == ranked
    assert result.evidence[0].sent_end is None
    assert result.verdict == "SUPPORTED"
    assert result.nli_scores == scores
    assert result.confidence == 0.8
    assert result.nli_model_name == settings.nli_model_name
