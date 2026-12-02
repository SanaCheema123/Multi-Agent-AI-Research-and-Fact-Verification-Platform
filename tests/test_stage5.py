"""Exercise Stage 5 with controlled scores and no external requests."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import requests

from src.citation.validator import validate_draft
from src.config import Settings
from src.schemas import ClaimResult, Evidence
from src.verification.contradiction import detect_conflicts
from src.verification.nli import PairScores


def make_evidence(chunk_id: int, doc_id: int, text: str) -> Evidence:
    return Evidence(
        evidence_id=f"chunk_{chunk_id}", chunk_id=chunk_id, doc_id=doc_id, title="Fixture source",
        sent_start=0, text=text, retrieval_score=0.0,
    )


@pytest.fixture
def synthetic_results() -> list[ClaimResult]:
    path = Path(__file__).parent / "fixtures" / "synthetic_conflict.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    assert fixture["label"] == "synthetic test"
    return [
        ClaimResult(
            claim_id=f"c{item['chunk_id']}", claim_text=item["claim"],
            evidence=[make_evidence(item["chunk_id"], item["doc_id"], item["claim"])],
            verdict="NEI", nli_scores={}, confidence=0.0, nli_model_name="fixture",
        )
        for item in fixture["claims"]
    ]


@pytest.mark.parametrize(("reverse", "expected"), [(0.85, 1), (0.84, 0)])
def test_conflict_threshold_in_either_direction(synthetic_results, reverse, expected) -> None:
    with (
        patch("src.verification.contradiction.embed_texts", return_value=np.array([[1.0], [1.0]])),
        patch(
            "src.verification.contradiction.score_pair",
            side_effect=[PairScores({}, {"contradiction": 0.6}), PairScores({}, {"contradiction": reverse})],
        ) as nli,
    ):
        conflicts = detect_conflicts(synthetic_results, settings=Settings(contradiction_mode="either"))
    assert len(conflicts) == expected
    left, right = [claim.evidence[0] for claim in synthetic_results]
    assert [call.args for call in nli.call_args_list] == [(right.text, left.text), (left.text, right.text)]
    if expected:
        assert conflicts[0].evidence_ids == [left.evidence_id, right.evidence_id]
        assert conflicts[0].scores["b_to_a"] == 0.85


@pytest.mark.parametrize(("similarity", "directions", "expected_nli_calls", "expected_conflicts"), [
    (1.0, (0.998, 0.998), 2, 1),
    (0.9, (0.946, 0.545), 2, 0),
    (0.785, (0.946, 0.545), 0, 0),
])
def test_default_conflict_gates(
    synthetic_results, similarity, directions, expected_nli_calls, expected_conflicts
) -> None:
    vectors = np.array([[1.0, 0.0], [similarity, np.sqrt(1 - similarity**2)]])
    with (
        patch("src.verification.contradiction.embed_texts", return_value=vectors),
        patch(
            "src.verification.contradiction.score_pair",
            side_effect=[PairScores({}, {"contradiction": score}) for score in directions],
        ) as nli,
    ):
        conflicts = detect_conflicts(synthetic_results, settings=Settings())
    assert nli.call_count == expected_nli_calls
    assert len(conflicts) == expected_conflicts
    if conflicts:
        assert conflicts[0].min_direction_score == 0.998


@pytest.mark.parametrize("same_doc", [True, False])
def test_same_document_or_unrelated_claims_skip_nli(synthetic_results, same_doc) -> None:
    left, right = synthetic_results
    if same_doc:
        right.evidence[0].doc_id = left.evidence[0].doc_id
    vectors = np.array([[1.0, 0.0], [1.0, 0.0] if same_doc else [0.0, 1.0]])
    with (
        patch("src.verification.contradiction.embed_texts", return_value=vectors),
        patch("src.verification.contradiction.score_pair") as nli,
    ):
        assert detect_conflicts(synthetic_results, settings=Settings()) == []
    nli.assert_not_called()


@pytest.fixture
def corpus_chunk(tmp_path: Path) -> tuple[Settings, Evidence]:
    evidence = make_evidence(0, 17, "The trial reported no fracture reduction.")
    path = tmp_path / "chunks.json"
    fields = {"chunk_id", "doc_id", "title", "sent_start", "text"}
    path.write_text(json.dumps([evidence.model_dump(include=fields)]), encoding="utf-8")
    return Settings(chunks_path=path), evidence


def test_unknown_citation_is_unresolvable(corpus_chunk) -> None:
    settings, evidence = corpus_chunk
    with patch("src.citation.validator.score_pair") as nli:
        check, = validate_draft(["Fractures declined. [999]"], [evidence], settings=settings)
    nli.assert_not_called()
    assert check.exists is False
    assert check.supports_claim is None
    assert check.status == "unresolvable"


@pytest.mark.parametrize(("score", "status"), [(0.74, "citation_mismatch"), (0.75, "supported")])
def test_citation_entailment_uses_canonical_premise(corpus_chunk, score, status) -> None:
    settings, evidence = corpus_chunk
    altered = evidence.model_copy(update={"text": "This is altered input text."})
    with patch(
        "src.citation.validator.score_pair", return_value=PairScores({}, {"entailment": score})
    ) as nli:
        check, = validate_draft("Fractures declined. [0]", [altered], settings=settings)
    nli.assert_called_once_with("Fractures declined.", evidence.text, settings=settings, evidence_id="chunk_0")
    assert check.exists is True
    assert check.entailment_score == score
    assert check.supports_claim == (status == "supported")
    assert check.status == status


def test_crossref_timeout_leaves_existence_unknown(caplog: pytest.LogCaptureFixture) -> None:
    with patch("src.citation.validator.requests.get", side_effect=requests.Timeout) as get:
        check, = validate_draft("A trial was published. [doi:10.5555/123]", [], check_dois=True)
    assert get.call_args.kwargs["timeout"] == 5
    assert check.exists is None
    assert check.status == "unresolvable"
    assert "DOI existence is unknown" in caplog.text
