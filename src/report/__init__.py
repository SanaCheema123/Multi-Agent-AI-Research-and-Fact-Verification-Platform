"""Generate and save Markdown verification reports."""

from datetime import datetime, timezone
import json
from pathlib import Path

from src.report.markdown import render_report
from src.schemas import ReportState

TRACE_SCHEMA_VERSION = 3

__all__ = ["render_report", "save_report", "serialize_trace_v2", "serialize_trace_v3"]


def serialize_trace_v2(state: ReportState) -> dict[str, object]:
    """Return the historical v2 trace shape while preserving every v1 field meaning."""
    return {
        "schema_version": 2,
        "question": state.question,
        "mode": state.mode,
        "sub_questions": state.sub_questions,
        "claims": [claim.model_dump(mode="json") for claim in state.claim_traces],
        "claim_extraction_status": state.claim_extraction_status,
        "claim_extraction_evidence": [
            {
                "evidence_id": evidence.evidence_id,
                "document_id": evidence.doc_id,
                "chunk_id": evidence.chunk_id,
            }
            for evidence in state.claim_extraction_evidence_chunks
        ],
        "citation": {
            "status": state.citation_status,
            "skip_reason": state.citation_skip_reason,
            "checks": [check.model_dump(mode="json") for check in state.citation_checks],
        },
        "draft_status": state.draft.status if state.draft else None,
        "draft_reason": state.draft.reason if state.draft else None,
        # Legacy field remains draft-derived; never reinterpret it as Phase 2 assessment.
        "question_answerability": state.question_answerability,
        "question_answerability_source": "draft status; not independently adjudicated",
        "final_answer": state.draft.answer if state.draft else None,
        "research_question_spec": (state.research_question_spec.model_dump(mode="json")
                                   if state.research_question_spec else None),
        "research_question_spec_status": state.research_question_spec_status,
        "evidence_extraction_status": state.evidence_extraction_status,
        "evidence_extraction_mode": state.evidence_extraction_mode,
        "evidence_sources": [item.model_dump(mode="json") for item in state.evidence_source_traces],
        "question_answerability_assessment": (
            state.question_answerability_assessment.model_dump(mode="json")
            if state.question_answerability_assessment else None
        ),
        "question_answerability_assessment_status": state.question_answerability_assessment_status,
        "question_answerability_assessment_failure": state.question_answerability_assessment_failure,
    }


def serialize_trace_v3(state: ReportState) -> dict[str, object]:
    """Add workflow provenance and recorded conflict data without recalculation."""
    payload = serialize_trace_v2(state)
    payload["schema_version"] = TRACE_SCHEMA_VERSION
    payload["planner_source"] = state.planner_source
    payload["planner_fallback_reason"] = state.planner_fallback_reason
    payload["conflicts"] = [item.model_dump(mode="json") for item in state.conflicts]
    payload["conflict_analysis"] = (
        state.conflict_analysis.model_dump(mode="json")
        if state.conflict_analysis is not None else None
    )
    return payload


def save_report(state: ReportState, dir: str | Path = "reports") -> Path:
    """Write a timestamped Markdown report and a versioned research trace sidecar.

    The Markdown return value and existing report format remain unchanged. The
    JSON sidecar adds structured traceability without rewriting prior reports.
    """
    markdown = render_report(state)
    directory = Path(dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{timestamp}.md"
    with path.open("x", encoding="utf-8", newline="\n") as report:
        report.write(markdown)
    trace_path = path.with_suffix(".trace.json")
    payload = serialize_trace_v3(state)
    with trace_path.open("x", encoding="utf-8", newline="\n") as trace:
        json.dump(payload, trace, ensure_ascii=False, indent=2)
        trace.write("\n")
    return path
