import json
from unittest.mock import Mock

import pytest
import requests

from src.agents import graph
from src.agents.claim_extractor import extract_claims
from src.agents.drafter import draft_answer
from src.citation import source_metadata, validator
from src.config import Settings
from src.report.markdown import render_report
from src.schemas import ClaimOrigin, ClaimResult, DraftSentence, DraftState, Evidence, ReportState
from src.verification.nli import PairScores


def chunk(row):
    return Evidence(evidence_id=f"chunk_{row}", chunk_id=row, doc_id=10 + row, title="A study",
                    sent_start=2, sent_end=4, text=f"Canonical passage {row}.", retrieval_score=.8)


def test_canonical_corpus_id_outside_drafter_input_is_invalid(monkeypatch):
    corpus = Mock(return_value=[chunk(0).model_dump(), chunk(1).model_dump()])
    nli = Mock()
    monkeypatch.setattr(validator, "load_chunk_metadata", corpus)
    monkeypatch.setattr(validator, "score_pair", nli)
    checks = validator.validate_draft("Claim. [1] [wrong]\nUncited conclusion.", [chunk(0)])
    assert [check.status for check in checks] == ["unresolvable", "unresolvable", "missing_reference"]
    assert [check.sentence_number for check in checks] == [1, 1, 2]
    corpus.assert_not_called()
    nli.assert_not_called()


def test_structured_citations_preserve_ids_and_independent_outcomes(monkeypatch):
    rows = [chunk(row) for row in range(3)]
    monkeypatch.setattr(validator, "load_chunk_metadata", lambda _: [item.model_dump() for item in rows])
    monkeypatch.setattr(validator, "score_pair", Mock(side_effect=[
        ValueError("scoring failed"), PairScores({}, {"entailment": .9}),
        PairScores({}, {"entailment": .03}),
    ]))
    checks = validator.validate_draft([DraftSentence(sentence_id=8, text="Claim.", chunk_ids=[0, 1, 2])], rows)
    assert [check.status for check in checks] == ["unverified", "supported", "citation_mismatch"]
    assert [(check.sentence_number, check.chunk_id) for check in checks] == [(8, 0), (8, 1), (8, 2)]
    assert checks[0].supports_claim is None


def test_drafter_preserves_valid_neighbors_of_rejected_citations(monkeypatch):
    monkeypatch.setattr("src.agents.structured.generate", Mock(return_value=json.dumps({"sentences": [
        {"text": "The trial reported a difference.", "chunk_ids": [0]},
        {"text": "The trial reported no harms.", "chunk_ids": [999]},
    ]})))
    rows = [chunk(0)]
    draft = draft_answer("What was reported?", rows)
    assert draft.answer == "The trial reported a difference. [0]\nThe trial reported no harms."
    assert draft.sentences[1].rejected_chunk_ids == [999]
    monkeypatch.setattr(validator, "load_chunk_metadata", lambda _: [rows[0].model_dump()])
    monkeypatch.setattr(validator, "score_pair", Mock(return_value=PairScores({}, {"entailment": .9})))
    checks = validator.validate_draft(draft.sentences, rows)
    assert [check.status for check in checks] == ["supported", "unresolvable"]


def test_drafter_retains_uncited_sentence_for_review(monkeypatch):
    monkeypatch.setattr("src.agents.structured.generate", Mock(return_value=json.dumps({"sentences": [
        {"text": "The trial reported a difference.", "chunk_ids": []},
    ]})))
    rows = [chunk(0)]
    draft = draft_answer("What was reported?", rows)
    assert draft.answer == "The trial reported a difference."
    check, = validator.validate_draft(draft.sentences, rows)
    assert check.status == "missing_reference"


def test_claim_lineage_uses_only_supplied_draft_sentence_ids(monkeypatch):
    sentence = DraftSentence(sentence_id=4, text="A result was observed.", chunk_ids=[8, 9])
    monkeypatch.setattr("src.agents.structured.generate", Mock(return_value=json.dumps({"claims": [
        {"text": "The trial observed a difference.", "source_ids": [4, 999]},
        {"text": "The study reported no harms.", "source_ids": [999]},
    ]})))
    result = extract_claims("Draft text", draft_sentences=[sentence])
    first, second = (result.origins[claim] for claim in result.claims)
    assert first == ClaimOrigin(draft_sentence_ids=[4], chunk_ids=[8, 9], incomplete=True)
    assert second == ClaimOrigin(incomplete=True)


def test_chunk_lineage_and_retrieval_query_associations(monkeypatch):
    item = chunk(0)
    monkeypatch.setattr("src.agents.structured.generate", Mock(return_value=json.dumps({"claims": [
        {"text": "The trial recorded a result.", "source_ids": [0]},
    ]})))
    result = extract_claims(evidence_chunks=[item])
    assert result.origins[result.claims[0]] == ClaimOrigin(chunk_ids=[0])
    monkeypatch.setattr(graph, "search", lambda *args, **kwargs: [item.model_dump()])
    monkeypatch.setattr(graph, "rerank", lambda query, candidates, **kwargs: candidates)
    update = graph._retrieve(ReportState(question="Q", sub_questions=["Sub A", "Sub B"]), Settings())
    assert update["retrieval_queries"] == {0: ["Sub A", "Sub B"]}
    assert update["evidence_chunks"] == [item]


@pytest.fixture
def record():
    return {"source": "MED", "title": "A publication title.", "pmid": "123",
            "abstractText": "<p>One two three four five six seven eight nine ten eleven twelve thirteen "
                            "fourteen fifteen sixteen seventeen eighteen.</p>"}


def response(records):
    reply = Mock(status_code=200)
    reply.json.return_value = {"hitCount": len(records), "resultList": {"result": records}}
    return reply


def test_verified_publication_identity_is_cached_and_urls_are_constrained(monkeypatch, record):
    source_metadata._verified_pmid.cache_clear()
    get = Mock(return_value=response([record]))
    monkeypatch.setattr(source_metadata.requests, "get", get)
    for _ in range(2):
        assert source_metadata.resolve_pmid(record["title"], record["abstractText"]) == "123"
    assert get.call_count == 1
    assert source_metadata.pubmed_url("123") == "https://pubmed.ncbi.nlm.nih.gov/123/"
    assert source_metadata.pubmed_url("123/evil") is None


def test_metadata_rejects_wrong_or_ambiguous_identity_and_recovers_from_outage(monkeypatch, record):
    source_metadata._verified_pmid.cache_clear()
    get = Mock(side_effect=[
        requests.Timeout(), response([{**record, "abstractText": "Unrelated result."}]),
        response([record, {**record, "pmid": "456"}]), response([record]),
    ])
    monkeypatch.setattr(source_metadata.requests, "get", get)
    for expected in (None, None, None, "123"):
        assert source_metadata.resolve_pmid(record["title"], record["abstractText"]) == expected
    assert get.call_count == 4


def test_summary_uses_completed_decisive_evidence_and_retains_draft_for_review():
    extraction, verification = chunk(0), chunk(1)
    completed = ClaimResult(claim_id="c1", claim_text="Verified finding text.", evidence=[verification],
                            verdict="SUPPORTED", confidence=.9, nli_model_name="local",
                            nli_scores={"chunk_1": {"entailment": .9}},
                            origin=ClaimOrigin(draft_sentence_ids=[1], chunk_ids=[0]))
    partial = completed.model_copy(update={"claim_id": "c2", "claim_text": "Provisional text.",
                                           "status": "partial"})
    state = ReportState(question="Research question?", evidence_chunks=[extraction],
                        retrieval_queries={0: ["Subquestion?"]}, results=[completed, partial],
                        draft=DraftState(status="ok", answer="Unsupported draft statement. [0]"),
                        source_pmids={verification.doc_id: "123"})
    report = render_report(state)
    summary = report.split("## Executive summary")[1].split("## Research methodology")[0]
    assert "Verified finding text" not in summary and "Provisional text" not in summary
    assert "Question-eligible finding" not in summary
    assert "NLI verification result only; research-question eligibility not assessed" in report
    assert "Unsupported draft statement" not in summary and "Unsupported draft statement" in report
    assert "## Unverified claims" in report and "Provisional text" in report
    assert "[Chunk 0](#report-evidence-0)" in report
    assert "[Chunk 1](#report-evidence-1)" in report and 'id="report-evidence-1"' in report
    assert "https://pubmed.ncbi.nlm.nih.gov/123/" in report
