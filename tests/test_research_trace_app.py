from pathlib import Path

from streamlit.testing.v1 import AppTest
import streamlit as st

from app import data_loaders
from src.agents import graph
from src.report import render_report
from src import report
from src.schemas import (
    ClaimEvidenceLink, ClaimTrace, DraftState, Evidence, EvidenceEligibilityAssessment,
    EvidenceSourceIdentity, FacetAssessment, QuestionAnswerabilityAssessment, QuestionFacet,
    ReportState, ResearchQuestionSpec, SourceFacetCoverage, VerificationProfile,
)


def _answerable_assessment(question: str) -> QuestionAnswerabilityAssessment:
    facets = ("population", "intervention", "comparator", "outcome", "study_design")
    spec = ResearchQuestionSpec(
        original_question=question,
        **{name: QuestionFacet(requirement="required", original_wording=name, normalized_value=name)
           for name in facets},
    )
    identity = EvidenceSourceIdentity(
        source_key="passage:34:chunk_12:12", identity_level="passage",
        document_ids=[34], evidence_ids=["chunk_12"], chunk_ids=[12],
    )
    facets_assessed = [FacetAssessment(
        facet=name, requested=getattr(spec, name), status="match",
        observed_original_wording=name, observed_normalized_value=name,
    ) for name in facets]
    coverage = SourceFacetCoverage(
        source_identity=identity, eligibility_status="compatible", required_facets_covered=list(facets),
        supporting_claim_ids=["claim-0001"], claim_verdicts={"claim-0001": "SUPPORTED"},
        claim_evidence_ids={"claim-0001": ["chunk_12"]}, reason="All required facets and linked support are present.",
    )
    return QuestionAnswerabilityAssessment(
        status="answerable", question_spec=spec,
        evidence_assessments=[EvidenceEligibilityAssessment(
            status="compatible", question_spec=spec, source_identity=identity,
            facet_assessments=facets_assessed, reason="All required facets matched.",
        )],
        supporting_source=identity, supporting_claim_ids=["claim-0001"],
        required_facets_covered=list(facets), source_coverage=[coverage], reason="One source independently qualifies.",
    )


def test_research_trace_is_visible_in_streamlit_and_saved(monkeypatch, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    evidence = Evidence(
        evidence_id="chunk_12", chunk_id=12, doc_id=34, title="Trial",
        sent_start=2, sent_end=3, text="The treatment reduced fractures.",
        retrieval_score=0.8, rerank_score=0.9,
    )
    compatible_evidence = evidence.model_copy(update={
        "evidence_id": "chunk_13", "chunk_id": 13, "doc_id": 35,
        "title": "Assessed trial", "text": "A separate assessed passage.",
    })
    trace = ClaimTrace(
        claim_id="claim-0001", original_position=1, claim_text="The treatment helps.",
        relevance_score=0.95, selection_status="selected", evaluation_status="completed",
        evidence=[evidence, compatible_evidence],
        nli_scores={
            "chunk_12": {"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08},
            "chunk_13": {"entailment": 0.88, "contradiction": 0.04, "neutral": 0.08},
        },
        verdict="SUPPORTED",
        nli_evidence_links=[ClaimEvidenceLink(
            claim_id="claim-0001", evidence_ids=["chunk_12"], document_ids=[34], chunk_ids=[12],
            evidence_text=evidence.text, verdict="SUPPORTED",
            nli_scores={"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08},
            eligibility_status="not_assessed", verification_status="scored",
        ), ClaimEvidenceLink(
            claim_id="claim-0001", evidence_ids=["chunk_13"], document_ids=[35], chunk_ids=[13],
            source_identity=EvidenceSourceIdentity(
                source_key="passage:35:chunk_13:13", identity_level="passage",
                document_ids=[35], evidence_ids=["chunk_13"], chunk_ids=[13],
            ),
            evidence_text=compatible_evidence.text, verdict="SUPPORTED",
            nli_scores={"entailment": 0.88, "contradiction": 0.04, "neutral": 0.08},
            eligibility_status="compatible", eligibility_source="research_source_trace",
            verification_status="scored",
        )],
    )
    state = ReportState(
        question="Does the treatment help?", sub_questions=["What happened in the trial?"],
        verification_profile=VerificationProfile(
            reranker="fixture", nli_model="fixture", pool_size=20,
            support_threshold=0.75, refute_threshold=0.75,
        ),
        draft=DraftState(status="insufficient_evidence", reason="Comparator was unclear."),
        claim_traces=[trace], citation_status="skipped",
        citation_skip_reason="draft_insufficient_evidence_has_no_answer",
        question_answerability="insufficient_evidence",
        question_answerability_assessment=_answerable_assessment("Does the treatment help?"),
        question_answerability_assessment_status="completed",
        report_markdown="",
    )
    state.report_markdown = render_report(state)
    monkeypatch.setattr(data_loaders, "startup_checks", lambda: data_loaders.Readiness("gemini", None))
    run_states = [state]
    monkeypatch.setattr(graph, "run", lambda question, mode, on_progress=None: run_states[-1])
    saved = tmp_path / "run.md"
    monkeypatch.setattr(report, "save_report", lambda state: saved)

    st.cache_resource.clear()
    ui = AppTest.from_file(str(root / "app" / "app.py")).run(timeout=15)
    ui.text_input(key="research_question").set_value("Does the treatment help?")
    next(button for button in ui.button if button.label == "Run").click().run(timeout=15)

    assert not ui.exception
    assert ui.session_state["research_report_path"] == str(saved)
    assert ui.session_state["research_trace_path"] == str(saved.with_suffix(".trace.json"))
    assert any("Research claim trace" in item.value for item in ui.subheader)
    assert any(item.label == "Independent answerability" and item.value == "answerable" for item in ui.metric)
    assert any("Legacy Draft-Derived Assessment: insufficient_evidence" in item.value for item in ui.caption)
    trace_table = next(frame.value for frame in ui.dataframe if "Claim ID" in frame.value.columns)
    assert trace_table.iloc[0]["Claim ID"] == "claim-0001"
    assert trace_table.iloc[0]["Selection"] == "selected"
    evidence_table = next(frame.value for frame in ui.dataframe
                          if "Eligibility status" in frame.value.columns)
    assert evidence_table.iloc[0]["Claim-level NLI verdict"] == "SUPPORTED"
    assert evidence_table.iloc[0]["Eligibility status"] == "not_assessed"
    assert evidence_table.iloc[0]["Eligible for research-question finding"] == "No"
    assert "not a confirmed question-eligible finding" in evidence_table.iloc[0]["Eligibility interpretation"]
    assert evidence_table.iloc[0]["Evidence ID"] == "chunk_12"
    assert evidence_table.iloc[1]["Eligibility status"] == "compatible"
    assert evidence_table.iloc[1]["Eligible for research-question finding"] == "Yes"
    assert evidence_table.iloc[1]["Evidence ID"] == "chunk_13"
    coverage_table = next(frame.value for frame in ui.dataframe if "Source identity" in frame.value.columns)
    assert coverage_table.iloc[0]["Eligibility"] == "compatible"
    assert coverage_table.iloc[0]["Required facets covered"] == "population, intervention, comparator, outcome, study_design"
    assert coverage_table.iloc[0]["Linked claims and evidence IDs"] == "claim-0001 (SUPPORTED): chunk_12"
    assert any("insufficient_evidence" in item.value for item in ui.caption)
    assert any("draft_insufficient_evidence_has_no_answer" in item.value for item in ui.caption)

    legacy = ReportState(question="Does the treatment help?", question_answerability="answer_provided")
    run_states.append(legacy)
    next(button for button in ui.button if button.label == "Run").click().run(timeout=15)
    assert any(item.label == "Independent answerability" and item.value == "not_assessed" for item in ui.metric)
    assert any("Independent Phase 2 assessment is unavailable" in item.value for item in ui.info)
    assert any("Legacy Draft-Derived Assessment: answer_provided" in item.value for item in ui.caption)
