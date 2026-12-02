"""Verify SciFact questions and inspect saved evaluation runs."""

import sys
from html import escape
import json
from pathlib import Path
from threading import Lock

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if sys.path[0] != str(ROOT):
    sys.path.insert(0, str(ROOT))

from app.data_loaders import (
    E2E_FIELDS, GOLD_FIELDS, GOLD_METHODS, RETRIEVAL_FIELDS, RETRIEVAL_METRICS, VERDICTS,
    Readiness, list_e2e_runs, load_json, load_predictions, startup_checks,
)
from app.phase6_results import DATASETS, LABELS, METHODS, load_export
from app.phase7_results import DATASET_NAMES, METHOD_NAMES, load_phase7
from app.experiments import load_experiment, load_production
from src.report import save_report
from src.report.markdown import (
    CITATION_ISSUES, CITATION_LABELS, answerability_statuses, claim_evidence_display,
    draft_review_warning, evidence_catalog, evidence_link, verification_profile_fields,
)
from src.schemas import ReportState

try:
    import plotly.express as px
except ModuleNotFoundError as error:
    if error.name != "plotly":
        raise
    px = None

RESULTS = ROOT / "results"
FINAL_RUN = "e2e_final_heldout.json"
PILOT_RUN = "e2e_dev30_retrieved_thr.json"
RUN_NAMES = {
    FINAL_RUN: "Final held-out",
    PILOT_RUN: "Dev pilot, retrieved thresholds",
    "e2e_dev30_gold_thresholds.json": "Dev pilot, gold thresholds",
    "e2e_dev30.json": "Dev pilot, baseline",
    "e2e_dev30_retrieved_thr_v1.json": "Dev pilot, retrieved thresholds (v1 snapshot)",
    "e2e_smoke.json": "Smoke test",
}
TITLE = "FactCheck AI: Multi-Agent Research and Fact-Verification"
VERDICT_COLORS = {"SUPPORTED": "#087443", "REFUTED": "#b42318", "NEI": "#475467", None: "#475467"}
SERIES_COLORS = ["#177a74", "#6658b0"]
EXAMPLES = (
    "Is vitamin D deficiency associated with increased fracture risk?",
    "Does regular exercise improve bone mineral density?",
)
STEPS = {
    "planner": "Plan", "retrieve": "Retrieve", "drafter": "Draft",
    "claim_extractor": "Extract claims", "relevance_filter": "Filter claims",
    "verifier": "Verify", "contradiction": "Check conflicts",
    "citation": "Check citations", "report": "Build report",
}
STATUS_ICONS = {"done": "✓", "failed": "×", "skipped": "–", "pending": "○", "running": "◐"}
STYLES = """
<style>
.fc-steps {display:grid;grid-template-columns:repeat(auto-fit,minmax(105px,1fr));gap:.45rem;
    list-style:none;margin:0;padding:0}
.fc-steps li {border:1px solid #cad8d5;border-radius:.55rem;padding:.55rem;
    overflow-wrap:anywhere}
.fc-steps span {display:block;font-size:.8rem}
.fc-steps .done {border-top:3px solid #087443}
.fc-steps .partial {border-top:3px solid #a16207}
.fc-steps .failed {border-top:3px solid #b42318}
.fc-steps .skipped {border-top:3px solid #64748b}
.fc-badge {display:inline-block;color:white;border-radius:999px;padding:.2rem .65rem;
    font-size:.75rem;font-weight:700;letter-spacing:.04em}
.fc-copy {white-space:pre-wrap;overflow-wrap:anywhere;margin:.3rem 0}
.fc-evidence {white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:.3rem 0}
</style>
"""


@st.cache_resource(show_spinner=False)
def graph_runner():
    """Keep a shared runner and reuse the graph's lazy, process-wide model caches."""
    from src.agents.graph import run

    lock = Lock()

    def run_serially(question: str, mode: str, progress) -> ReportState:
        if not lock.acquire(blocking=False):
            progress("queue", "queued")
            lock.acquire()
        try:
            return run(question, mode=mode, on_progress=progress)
        finally:
            lock.release()

    return run_serially


def _table(rows: list[dict]) -> None:
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _plain(value: str) -> None:
    st.markdown(f'<div class="fc-copy">{escape(value)}</div>', unsafe_allow_html=True)


def _show_draft(state: ReportState) -> None:
    st.subheader("Draft answer")
    draft = state.draft
    if draft is None:
        st.info("No draft was recorded.")
    elif draft.status == "ok" and draft.answer:
        with st.container(border=True):
            st.info("Draft status: generation ok")
            st.caption("Draft for review. Claim verdicts and citation checks are shown below.")
            warning = draft_review_warning(state)
            if warning:
                st.warning(warning)
            _plain(draft.answer)
    elif draft.status == "insufficient_evidence":
        st.warning("Insufficient evidence")
        _plain(draft.reason or "No reason was recorded.")
    elif draft.status == "failed":
        st.error("Draft generation failed")
        _plain(draft.error_type or "Unknown error")
    else:
        st.warning("The draft was marked OK, but no answer was recorded.")


def _show_claims(state: ReportState) -> None:
    st.subheader("Claims")
    if not state.results:
        st.info("None")
        return
    links_by_claim_evidence = {
        (link.claim_id, evidence_id): link
        for trace in state.claim_traces for link in trace.nli_evidence_links
        for evidence_id in link.evidence_ids
    }
    for claim in state.results:
        top = claim.evidence[0] if claim.evidence else None
        with st.container(border=True):
            badge, pair_score = st.columns([1, 3])
            badge.markdown(
                f'<span class="fc-badge" style="background:{VERDICT_COLORS.get(claim.displayed_result, VERDICT_COLORS[None])}">'
                f"{claim.displayed_result.upper()}</span>",
                unsafe_allow_html=True,
            )
            if claim.verdict is not None:
                pair_score.caption(f"Max pair score · {claim.confidence:.0%}")
                pair_score.progress(claim.confidence)
            _plain(claim.claim_text)
            if claim.unresolved_evidence:
                st.warning(f"Passages cast opposing votes. Raw NLI verdict: {claim.verdict or 'unverified'}. Scope requires review.")
            elif claim.displayed_result == "Provisional":
                st.caption(f"Raw NLI verdict: {claim.verdict}.")
            if claim.reason:
                _plain(claim.reason)
            if claim.status != "completed":
                st.warning("Verification is incomplete.")
            if state.mode == "research":
                origin = claim.origin
                if origin is None or origin.incomplete:
                    st.caption("Extraction lineage is missing or incomplete.")
                if origin and origin.draft_sentence_ids:
                    st.caption("Draft sentences · " + ", ".join(map(str, origin.draft_sentence_ids)))
                if origin and origin.chunk_ids:
                    st.markdown("Extraction sources · " + ", ".join(
                        evidence_link(chunk_id, "evidence") for chunk_id in origin.chunk_ids))
            for label, evidence in (
                ("Top retrieved evidence", top), ("Decisive NLI evidence", claim.decisive_evidence),
            ):
                detail = evidence.title if evidence else "None"
                if evidence is None and label.startswith("Decisive") and claim.verdict == "NEI":
                    detail = "None (NEI is a threshold outcome)"
                title = escape(" ".join(detail.split()))
                st.markdown(
                    f'<div class="fc-evidence" title="{title}"><strong>{label}</strong> · {title}</div>',
                    unsafe_allow_html=True,
                )
                if evidence:
                    st.markdown(evidence_link(evidence.chunk_id, "evidence"))
            with st.expander("View evidence"):
                if not claim.evidence:
                    st.info("No evidence recorded.")
                for item in claim.evidence:
                    _plain(f"{item.title} · doc_id {item.doc_id}")
                    _plain(" ".join(item.text.split())[:200])
            if claim.evidence:
                with st.expander("Technical details"):
                    rows = []
                    for item in claim.evidence:
                        scores = claim.nli_scores.get(item.evidence_id, {})
                        link = links_by_claim_evidence.get((claim.claim_id, item.evidence_id))
                        display = claim_evidence_display(link)
                        rows.append({
                            "Evidence ID": item.evidence_id,
                            "doc_id": item.doc_id, "chunk_id": item.chunk_id, "sent_start": item.sent_start,
                            "Claim-level NLI verdict": link.verdict if link else claim.verdict,
                            "Retrieval provenance": display["retrieval_provenance"],
                            "Eligibility status": display["eligibility_status"],
                            "Eligible for research-question finding": display["research_question_eligible"],
                            "Eligibility interpretation": display["eligibility_note"],
                            "Retrieval score": item.retrieval_score, "Rerank score": item.rerank_score,
                            **{label: (link.nli_scores.get(label) if link and link.nli_scores else scores.get(label))
                               for label in ("entailment", "neutral", "contradiction")},
                        })
                    _table(rows)


def _show_conflicts(state: ReportState) -> None:
    st.subheader("Potential conflicts")
    st.caption("Potential conflicts need human review of populations, outcomes, and study conditions.")
    if analysis := state.conflict_analysis:
        st.caption(f"Passage pairs scored: {analysis.scored}/{analysis.eligible} · "
                   f"Same claim: {analysis.same_claim_scored} · Cross claim: {analysis.cross_claim_scored}")
        if analysis.budget_skipped or analysis.claims_skipped or analysis.failed or analysis.cross_unavailable:
            st.warning(f"Analysis incomplete. Budget skips: {analysis.budget_skipped}. "
                       f"Claims beyond limit: {analysis.claims_skipped}. Failed pairs: {analysis.failed}. "
                       f"Cross-claim unavailable: {analysis.cross_unavailable}.")
    if not state.conflicts:
        st.info("None")
        return
    claims = {claim.claim_id: claim for claim in state.results}
    for conflict in state.conflicts:
        _plain(f"{'Same claim' if conflict.kind == 'same_claim' else 'Cross claim'} · Scope {conflict.scope}")
        _plain(conflict.explanation)
        for index, claim_id in enumerate((conflict.claim_id_a, conflict.claim_id_b)):
            claim = claims.get(claim_id)
            _plain(f"{'AB'[index]} · {claim.claim_text if claim else claim_id}")
            evidence_id = conflict.evidence_ids[index] if index < len(conflict.evidence_ids) else None
            evidence = next((item for item in claim.evidence if item.evidence_id == evidence_id), None) if claim else None
            if evidence:
                _plain(f"doc_id {evidence.doc_id} · {evidence.title}")
                st.markdown(evidence_link(evidence.chunk_id, "evidence"))
                _plain(" ".join(evidence.text.split())[:200])
            else:
                st.info("Evidence unavailable.")
        with st.expander("Technical details"):
            _table([{
                **{name: conflict.scores.get(name) for name in ("topic_similarity", "a_to_b", "b_to_a")},
                "min_direction_score": conflict.min_direction_score,
            }])


def _show_checks(state: ReportState) -> None:
    st.subheader("Citation checks")
    if state.citation_checks:
        rows = pd.DataFrame([{
            "Sentence": check.sentence_number, "Reference": check.reference or "None",
            "Status": CITATION_LABELS.get(check.status, check.status),
            "Entailment score": check.entailment_score, "Title match score": check.title_match_score,
            "Detail": check.detail,
        } for check in state.citation_checks])
        highlighted = rows[["Sentence", "Reference", "Status"]].style.apply(
            lambda row: ["background-color: #fff2cc; color: #713f12" if row["Status"] != "Supported" else ""] * len(row),
            axis=1,
        )
        st.dataframe(highlighted, hide_index=True, use_container_width=True)
        if any(check.status in CITATION_ISSUES for check in state.citation_checks):
            st.warning("Review the flagged draft references before relying on the draft.")
        for check in state.citation_checks:
            if check.chunk_id is not None:
                st.markdown(f"Sentence {check.sentence_number} · " + evidence_link(check.chunk_id, "evidence"))
        with st.expander("Technical details"):
            st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.info("None")
    with st.expander("Technical details · Off-topic claims"):
        if state.off_topic_claims:
            _table([{"Claim": claim, "Relevance score": state.relevance_scores.get(claim)}
                    for claim in state.off_topic_claims])
        else:
            st.info("None")
    with st.expander("Rejected claims"):
        if state.rejected_claims:
            _table([{"Claim": item.get("preview"), "Reason": item.get("reason")}
                    for item in state.rejected_claims])
        else:
            st.info("None")


def _show_run_summary(state: ReportState) -> None:
    st.subheader("Pipeline progress")
    st.caption(f"Workflow status · {state.workflow_status.title()}")
    steps = []
    for node, label in STEPS.items():
        status = state.node_status.get(node)
        display_status = "completed" if status == "done" else status
        icon = STATUS_ICONS.get(status, "—")
        steps.append(
            f'<li class="{status or ""}"><strong>{label}</strong>'
            f'<span>{icon} {display_status or "Not recorded"}</span></li>'
        )
    st.markdown(f'<ol class="fc-steps">{"".join(steps)}</ol>', unsafe_allow_html=True)
    with st.expander("Technical details"):
        _table([{"Node": node, "Status": status, "Time (seconds)": state.timings.get(node)}
                for node, status in state.node_status.items()])
        if state.inference_counts:
            _table([{"Inference counter": name, "Count": count}
                    for name, count in sorted(state.inference_counts.items())])
        for error in state.errors:
            _plain(f"{error.node} · {error.error_type}\n{error.message}")
    if state.errors:
        st.warning("The pipeline recorded errors. Open Technical details for the affected nodes.")

    st.subheader("Verification summary")
    summary = state.verification_counts
    st.caption(f"Extracted claims: {summary['Extracted claims']} | Evaluated claims: {summary['Evaluated claims']}")
    counts = [
        (label, summary[key]) for label, key in (
            ("Supported", "SUPPORTED"), ("Refuted", "REFUTED"), ("Not enough info", "NEI"),
            ("Unverified", "Unverified"), ("Unresolved conflict", "Unresolved conflict"),
            ("Provisional", "Provisional"),
        )
    ] + [
        ("Conflicts", len(state.conflicts)),
        ("Citation issues", sum(check.status in CITATION_ISSUES for check in state.citation_checks)),
    ]
    for column, (label, count) in zip(st.columns(len(counts)), counts, strict=True):
        column.metric(label, count)


def _show_claim_trace(state: ReportState) -> None:
    st.subheader("Research claim trace")
    st.caption(
        f"Legacy Draft-Derived Assessment: {state.question_answerability} · "
        f"Citation checks: {state.citation_status}"
        + (f" ({state.citation_skip_reason})" if state.citation_skip_reason else "")
    )
    if not state.claim_traces:
        st.info("No extracted-claim trace is available for this run.")
        return
    _table([{
        "Claim ID": claim.claim_id,
        "Extraction position": claim.original_position,
        "Claim": claim.claim_text,
        "Relevance": claim.relevance_score,
        "Selection": claim.selection_status,
        "Exclusion reason": claim.exclusion_reason,
        "Evaluation": claim.evaluation_status,
        "NLI verdict": claim.verdict,
        "Final verdict": claim.final_verdict,
    } for claim in state.claim_traces])
    for claim in state.claim_traces:
        with st.expander(f"{claim.claim_id} · extraction position {claim.original_position}"):
            _plain(claim.claim_text)
            if claim.exclusion_reason:
                st.caption(f"Exclusion reason: {claim.exclusion_reason}")
            if claim.evidence:
                rows = []
                for evidence in claim.evidence:
                    scores = claim.nli_scores.get(evidence.evidence_id, {})
                    link = next((item for item in claim.nli_evidence_links
                                 if evidence.evidence_id in item.evidence_ids), None)
                    display = claim_evidence_display(link)
                    rows.append({
                        "Evidence ID": evidence.evidence_id,
                        "Document ID": evidence.doc_id,
                        "Chunk ID": evidence.chunk_id,
                        "Sentence span": (f"{evidence.sent_start}–{evidence.sent_end}"
                                          if evidence.sent_end is not None else f"{evidence.sent_start} (start only)"),
                        "Retrieval score": evidence.retrieval_score,
                        "Rerank score": evidence.rerank_score,
                        "Claim-level NLI verdict": link.verdict if link else claim.verdict,
                        "Retrieval provenance": display["retrieval_provenance"],
                        "Eligibility status": display["eligibility_status"],
                        "Eligible for research-question finding": display["research_question_eligible"],
                        "Eligibility interpretation": display["eligibility_note"],
                        "Entailment": link.nli_scores.get("entailment") if link and link.nli_scores else scores.get("entailment"),
                        "Contradiction": link.nli_scores.get("contradiction") if link and link.nli_scores else scores.get("contradiction"),
                        "Neutral": link.nli_scores.get("neutral") if link and link.nli_scores else scores.get("neutral"),
                    })
                traced_ids = {item.evidence_id for item in claim.evidence}
                for link in claim.nli_evidence_links:
                    display = claim_evidence_display(link)
                    for index, evidence_id in enumerate(link.evidence_ids):
                        if evidence_id in traced_ids:
                            continue
                        rows.append({
                            "Evidence ID": evidence_id,
                            "Document ID": link.document_ids[index] if index < len(link.document_ids) else None,
                            "Chunk ID": link.chunk_ids[index] if index < len(link.chunk_ids) else None,
                            "Sentence span": "Unavailable",
                            "Retrieval score": None,
                            "Rerank score": None,
                            "Claim-level NLI verdict": link.verdict,
                            "Retrieval provenance": display["retrieval_provenance"],
                            "Eligibility status": display["eligibility_status"],
                            "Eligible for research-question finding": display["research_question_eligible"],
                            "Eligibility interpretation": display["eligibility_note"],
                            "Entailment": link.nli_scores.get("entailment"),
                            "Contradiction": link.nli_scores.get("contradiction"),
                            "Neutral": link.nli_scores.get("neutral"),
                        })
                _table(rows)
            elif claim.selection_status == "selected":
                st.caption("No evidence was recorded for this selected claim.")


def _show_independent_answerability(state: ReportState) -> None:
    st.subheader("Independent Research Question Answerability (Phase 2)")
    st.caption(
        "A source must independently pass eligibility, cover every required question facet, and have "
        "qualifying linked NLI support. Facets from different sources are not combined."
    )
    execution, result_status = answerability_statuses(state)
    status_columns = st.columns(2)
    status_columns[0].metric("Assessment execution", execution)
    status_columns[1].metric("Independent answerability", result_status)
    st.caption(f"Legacy Draft-Derived Assessment: {state.question_answerability}")

    assessment = state.question_answerability_assessment
    if assessment is None:
        if state.question_answerability_assessment_failure:
            st.error(f"Independent assessment failed: {state.question_answerability_assessment_failure}")
        elif execution == "not_run":
            st.info("Independent Phase 2 assessment is unavailable; no result was recorded.")
        else:
            st.info("No independent Phase 2 assessment result was recorded.")
        return

    st.caption(f"Validated question specification: {assessment.question_spec.original_question}")
    if assessment.supporting_source:
        st.caption(f"Supporting source: {assessment.supporting_source.source_key}")
    if assessment.supporting_claim_ids:
        st.caption("Supporting claim IDs: " + ", ".join(assessment.supporting_claim_ids))
    if assessment.required_facets_covered:
        st.caption("Overall required facets covered: " + ", ".join(assessment.required_facets_covered))
    if assessment.required_facets_missing:
        st.caption("Overall required facets missing: " + ", ".join(assessment.required_facets_missing))
    if assessment.reason:
        _plain(f"Assessment rationale: {assessment.reason}")

    st.markdown("**Per-source facet coverage**")
    if assessment.source_coverage:
        rows = []
        for coverage in assessment.source_coverage:
            identity = coverage.source_identity
            source_label = (
                f"{identity.source_key} · {identity.identity_level} · "
                f"documents {identity.document_ids} · evidence {identity.evidence_ids} · chunks {identity.chunk_ids}"
            )
            if identity.study_id_verified and identity.study_id:
                source_label += f" · verified study {identity.study_id}"
            linked = []
            for claim_id, verdict in coverage.claim_verdicts.items():
                evidence_ids = coverage.claim_evidence_ids.get(claim_id, [])
                linked.append(f"{claim_id} ({verdict or 'unavailable'}): {', '.join(evidence_ids) or 'no evidence IDs'}")
            rows.append({
                "Source identity": source_label,
                "Eligibility": coverage.eligibility_status,
                "Required facets covered": ", ".join(coverage.required_facets_covered) or "None",
                "Required facets unresolved/not covered": ", ".join(coverage.required_facets_unresolved) or "None",
                "Linked claims and evidence IDs": "; ".join(linked) or "None",
                "Source rationale": coverage.reason or "Unavailable",
            })
        _table(rows)
    else:
        st.info("No per-source coverage was recorded.")

    if assessment.conflicts:
        st.warning("Conflicting evidence is unresolved; no source was selected as the winner.")
        _table([{
            "Conflict type": conflict.kind,
            "Sources": ", ".join(identity.source_key for identity in conflict.source_identities),
            "Claim ID": conflict.claim_id,
            "Facet": conflict.facet,
            "Description": conflict.description,
        } for conflict in assessment.conflicts])


def verify_page(checks: Readiness) -> None:
    mode = st.radio("Verification mode", ("research", "claim"), horizontal=True, key="verification_mode",
                    format_func={"research": "Research question", "claim": "Direct claim (offline)"}.get)
    offline = mode == "claim"
    st.header("Verify a claim" if offline else "Verify a question")
    if offline:
        st.caption("Enter one factual statement. This mode searches local SciFact evidence and scores your claim. "
                   "Research drafting, claim extraction, and citation validation are skipped.")
    else:
        st.caption("The configured LLM receives your question and retrieved evidence.")
    for diagnostic in (*checks.blockers, *checks.warnings):
        st.warning(diagnostic)
    if checks.provider_issue and not offline:
        st.warning(checks.provider_issue + " Direct claim verification is available with local artifacts.")
    with st.form("verify"):
        question = st.text_input("Factual claim" if offline else "Research question",
                                 key="direct_claim" if offline else "research_question")
        submitted = st.form_submit_button("Run", type="primary",
                                          disabled=bool(checks.blockers or (checks.provider_issue and not offline)))
    if submitted:
        if not question.strip():
            st.warning("Enter text to verify.")
        else:
            st.session_state.pop("report_state", None)
            st.session_state.pop("research_report_path", None)
            st.session_state.pop("research_trace_path", None)
            st.session_state.pop("research_trace_save_error", None)
            tracker = st.empty()
            tracker.info("Starting verification…")

            def progress(node, status):
                if node == "queue":
                    tracker.info("Waiting for another verification run to finish.")
                else:
                    tracker.info(f"{STEPS.get(node, node)} · {'completed' if status == 'done' else status}")

            try:
                st.session_state.report_state = graph_runner()(question, mode, progress)
                if mode == "research":
                    try:
                        saved_report = save_report(st.session_state.report_state)
                        st.session_state.research_report_path = str(saved_report)
                        st.session_state.research_trace_path = str(saved_report.with_suffix(".trace.json"))
                    except OSError as error:
                        st.session_state.research_trace_save_error = type(error).__name__
            except Exception as error:
                st.error("The graph could not complete. Check the pipeline configuration.")
                _plain(type(error).__name__)
            finally:
                tracker.empty()

    state = st.session_state.get("report_state")
    if state is None or state.mode != mode:
        return
    st.caption("Results for")
    _plain(state.question)
    if offline:
        _show_run_summary(state)
        _show_claims(state)
        if state.conflict_analysis:
            _show_conflicts(state)
        if catalog := evidence_catalog(state, "evidence"):
            st.markdown(catalog, unsafe_allow_html=True)
        return
    if any(error.error_type == "LLMError" for error in state.errors):
        st.info("Switch to Direct claim (offline) to check a specific factual statement with local evidence.")
    overview, report = st.tabs(["Overview", "Report"])
    with overview:
        if saved_path := st.session_state.get("research_report_path"):
            st.caption(
                f"Research report saved: {saved_path} · Structured trace saved: "
                f"{st.session_state.get('research_trace_path', 'Unavailable')}"
            )
        elif save_error := st.session_state.get("research_trace_save_error"):
            st.warning(f"The research trace could not be saved ({save_error}).")
        if state.verification_profile:
            st.subheader("Effective verification profile")
            _table([verification_profile_fields(state.verification_profile)])
        _show_independent_answerability(state)
        _show_run_summary(state)
        _show_draft(state)
        _show_claims(state)
        _show_conflicts(state)
        _show_checks(state)
        _show_claim_trace(state)
        if catalog := evidence_catalog(state, "evidence"):
            st.subheader("Evidence passages")
            st.markdown(catalog, unsafe_allow_html=True)
    with report:
        if state.report_markdown:
            st.download_button("Download Markdown", state.report_markdown, "verification-report.md",
                               mime="text/markdown")
            st.markdown(state.report_markdown, unsafe_allow_html=True)
        else:
            st.warning("No Markdown report was generated.")


def _sample(n: int) -> str:
    return f"n = {n}" + (" · small sample, wide confidence interval" if n < 100 else "")


def _ci_text(bounds: list[float]) -> str:
    return f"{bounds[0]:.1%} – {bounds[1]:.1%}"


def _chart(figure, key: str) -> None:
    st.plotly_chart(figure, use_container_width=True, key=key)


def _retrieval() -> None:
    st.subheader("Retrieval")
    st.caption(
        "Recall@k is the share of claims with a gold document among the first k retrieved documents. "
        "MRR rewards finding the first gold document higher in the ranking."
    )
    rows = []
    for label, filename in (
        ("Without reranker", "retrieval_no_rerank.json"),
        ("With reranker", "retrieval_minilm_rerank.json"),
    ):
        result = load_json(RESULTS / filename, RETRIEVAL_FIELDS)
        if result.data is None:
            st.warning(result.error)
            continue
        data = result.data
        rows.append({"Run": label, "n": data["evaluated_claims"],
                     **{metric.upper(): data[metric] for metric in RETRIEVAL_METRICS}})
    if rows:
        st.caption(" · ".join(f"{row['Run']}: {_sample(row['n'])}" for row in rows))
        _table(rows)
        if px:
            frame = pd.DataFrame(rows).melt(id_vars=["Run", "n"], var_name="Metric", value_name="Score")
            _chart(px.bar(frame, x="Metric", y="Score", color="Run", barmode="group", hover_data=["n"],
                          range_y=[0, 1], color_discrete_sequence=SERIES_COLORS,
                          title="Recall and reciprocal rank"), "retrieval")


def _gold() -> None:
    st.subheader("NLI · GOLD EVIDENCE")
    st.caption(
        "The model receives annotated evidence directly. Accuracy is the share of correct verdicts. "
        "Here, Macro-F1 averages the F1 scores for Supported and Refuted. "
        "The Wilson interval shows uncertainty around the measured accuracy."
    )
    result = load_json(RESULTS / "nli_gold_zero_shot.json", GOLD_FIELDS)
    if result.data is None:
        st.warning(result.error)
        return
    data = result.data
    st.caption(_sample(data["evaluated_pairs"]))
    _table([{
        "Method": method, "Accuracy": data[method]["accuracy"],
        "Macro-F1": data[method]["macro_f1_support_contradict"],
        "Wilson 95% CI": _ci_text(data[method]["accuracy_wilson_95_ci"]),
        "NEI predictions": data[method]["nei_predictions"],
    } for method in GOLD_METHODS])


def _show_predictions(path: Path) -> None:
    st.markdown("**Verdict distribution**")
    predictions = load_predictions(path.with_name(f"{path.stem}_predictions.csv"))
    if predictions.data is None:
        st.info(predictions.error)
        return
    n = sum(row["Count"] for row in predictions.data if row["Series"] == "Actual")
    if px:
        st.caption(_sample(n))
        _chart(px.bar(pd.DataFrame(predictions.data), x="Verdict", y="Count", color="Series",
                      barmode="group", color_discrete_sequence=SERIES_COLORS), f"{path.name}-verdicts")
    else:
        st.caption(_sample(n))
        _table(predictions.data)


def _e2e_run(path: Path, label: str) -> None:
    st.subheader(label)
    result = load_production(path)
    if result.data is None:
        st.warning(result.error)
        return
    data = result.data
    st.caption(data["verification_status"])
    st.caption(_sample(data["evaluated_claims"]))
    _table([{"Accuracy": data["accuracy"], "Wilson 95% CI": _ci_text(data["accuracy_wilson_95_ci"]),
             "Macro-F1": data["macro_f1"], "Support threshold": data["support_threshold"],
             "Refute threshold": data["refute_threshold"]}])
    _table([{"Verdict": verdict, **{name: data["per_class"][verdict][name]
                                  for name in ("precision", "recall", "f1")}} for verdict in VERDICTS])
    order = [data["confusion_matrix_labels"].index(label) for label in VERDICTS]
    matrix = [[data["confusion_matrix"][i][j] for j in order] for i in order]
    if path.name == FINAL_RUN:
        nei = VERDICTS.index("NEI")
        accuracy, macro, recall = st.columns(3)
        accuracy.metric("Retrieval-to-verdict claim verification accuracy", f"{data['accuracy']:.2%}")
        macro.metric("Macro-F1", f"{data['macro_f1']:.2%}")
        recall.metric("NEI recall", f"{data['per_class']['NEI']['recall']:.1%}")
        recall.caption(f"{matrix[nei][nei]}/{sum(matrix[nei])} gold NEI claims correctly labeled")
        st.caption("SciFact held-out development slice · 30 claims per verdict · rows actual, columns predicted.")
        if data.get("retrieval_hit_rate") is not None:
            st.caption(f"Gold document hit rate among final passages · {data['retrieval_hit_rate']:.2%} "
                       f"({data['retrieval_hits']}/{data['claims_with_gold']} claims with gold sources).")
        summary = {key: data[key] for key in ("split", "evaluated_claims", "accuracy", "macro_f1",
                                             "confusion_matrix_labels", "confusion_matrix", "per_class",
                                             "verification_status")}
        summary.update(dataset="SciFact", source_metrics=path.name,
                       source_predictions=path.with_name(f"{path.stem}_predictions.csv").name
                       if path.with_name(f"{path.stem}_predictions.csv").is_file() else None,
                       retrieval_hit_rate=data.get("retrieval_hit_rate"),
                       claims_with_gold=data.get("claims_with_gold"),
                       retrieval_hits=data.get("retrieval_hits"))
        st.download_button("Download production benchmark summary",
                           json.dumps({"schema_version": 1, **summary}, indent=2),
                           "production-benchmark-summary.json", mime="application/json")
    if px:
        _chart(px.imshow(matrix, x=list(VERDICTS), y=list(VERDICTS), text_auto=True, aspect="auto",
                         labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                         color_continuous_scale="Teal", title="Confusion matrix"), f"{path.name}-matrix")
    else:
        _table([{"Actual / predicted": label, **dict(zip(VERDICTS, row, strict=True))}
                for label, row in zip(VERDICTS, matrix, strict=True)])
    _show_predictions(path)


def _colab_evaluation() -> None:
    st.subheader("Configuration A experiments")
    st.caption("Colab experiment conditions use their own evidence inputs, evaluation samples, and aggregation settings.")
    manifests = sorted((RESULTS / "experiments").glob("*.experiment.json"))
    if not manifests:
        st.info("Colab source artifacts are unavailable. Accuracy, Macro-F1, per-class scores, training curves, "
                "TF-IDF retrieval metrics, challenge results, and fusion results are pending artifact validation.")
        st.caption("See docs/colab-evaluation-transfer.md for the lightweight transfer procedure.")
        return
    runs = [load_experiment(path) for path in manifests]
    for run in runs:
        if run.error:
            st.warning(run.error)
    data = [run.data for run in runs if run.data is not None]
    if not data:
        return
    st.caption("Pair accuracy uses supplied evidence. Retrieved accuracy scores claim verdicts after TF-IDF retrieval and aggregation.")
    st.caption("Gold-pair Macro-F1, macro precision, and macro recall average SUPPORTED and REFUTED. "
               "NEI predictions still count as errors and appear in the matrices.")
    st.caption("The strict subset excludes flagged near-duplicate claims and documents shared with training. "
               "Residual overlap may remain.")
    metric_columns = {"accuracy": "Accuracy", "macro_precision": "Macro precision",
                      "macro_recall": "Macro recall", "macro_f1": "Macro-F1"}
    def scores(row):
        return {label: f"{row[key]:.2%}" if row.get(key) is not None else "Unavailable"
                for key, label in metric_columns.items()}

    _table([{"Evaluation": row["name"].split(" / ")[0], "Model": row["model"], "Samples": row["n"],
             **scores(row), "Verification": row["status"]} for row in data])
    choice = st.selectbox("Experiment details", range(len(data)), format_func=lambda index: data[index]["name"])
    run = data[choice]
    retrieved = [row for row in data if row["condition"] in {"retrieved", "fusion"}]
    matching = retrieved if run in retrieved else [row for row in data if all(row[key] == run[key] for key in
                ("condition", "dataset", "split", "n", "retrieval", "aggregation", "labels", "macro_labels"))]
    points = [{"Model": row["model"], "Metric": metric, "Score": row[key]}
              for row in matching for key, metric in metric_columns.items() if row.get(key) is not None]
    if px and points and len(matching) > 1:
        figure = px.bar(pd.DataFrame(points), x="Model", y="Score", color="Metric", barmode="group",
                        range_y=[0, 1], title="Model comparison for the selected evidence condition")
        figure.update_yaxes(tickformat=".0%")
        _chart(figure, "colab-model-comparison")
    st.caption(f"Retrieval · {run['retrieval']} | Aggregation · {run['aggregation']}")
    st.caption("Source files · " + ", ".join(run["source_files"]))
    if run["matrix"] is not None:
        labels = run["labels"]
        st.caption("Confusion matrix · rows actual, columns predicted.")
        _table([{"Actual": label, **dict(zip(labels, row, strict=True))}
                for label, row in zip(labels, run["matrix"], strict=True)])
        _table([{"Label": label, **row} for label, row in zip(labels, run["classes"], strict=True)])
        if px:
            _chart(px.imshow(run["matrix"], x=labels, y=labels, text_auto=True, aspect="auto",
                             labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                             color_continuous_scale="Teal"), "colab-confusion-matrix")
    else:
        st.info("Confusion matrix and per-class metrics are unavailable.")
    st.subheader("Retrieved evidence and dual-model fusion")
    _table([{"Model": row["model"], "Claims": row["n"], **scores(row),
             "NEI recall": f"{row['classes'][row['labels'].index('NEI')]['recall']:.2%}"}
            for row in retrieved if row["classes"] and "NEI" in row["labels"]])
    retrieval = next((row for row in retrieved if row["hit_at_5"] is not None and row["mrr_at_5"] is not None), None)
    if retrieval:
        st.caption("TF-IDF retrieval metrics recomputed from ranked documents for claims with annotated gold documents.")
        hit, rank = st.columns(2)
        hit.metric("Hit Rate@5", f"{retrieval['hit_at_5']:.2%}")
        rank.metric("MRR@5", f"{retrieval['mrr_at_5']:.4f}")

    st.subheader("Recorded fine-tuning curves")
    epochs = next((row["epochs"] for row in data if row["epochs"]), [])
    for name, columns in (("Loss", {"train_loss": "Training loss", "validation_loss": "Validation loss"}),
                          ("Accuracy", {"validation_accuracy": "Validation accuracy"})):
        points = [{"Epoch": row["epoch"], "Series": label, "Value": row[column]}
                  for row in sorted(epochs, key=lambda item: item["epoch"])
                  for column, label in columns.items() if row[column] is not None]
        if points and px:
            _chart(px.line(pd.DataFrame(points), x="Epoch", y="Value", color="Series", markers=True,
                           title=f"Recorded {name.lower()}"), f"colab-{name}")
        elif points:
            _table(points)
        else:
            st.info(f"Recorded {name.lower()} is unavailable.")
    st.caption("Training loss was logged at intermediate steps. Validation loss and accuracy were logged at epoch ends. "
               "Training accuracy was unavailable in the export.")

    st.subheader("Model selection and limitations")
    st.markdown("The pretrained DeBERTa remains in production. The fine-tuned model improves aggregate retrieved-evidence "
                "accuracy but misses more insufficient-evidence claims, increasing false support and false refutation "
                "on gold NEI claims. The fusion result is an offline Colab comparison. The production benchmark uses "
                "a separate sample, retriever, and decision pipeline.")
    st.caption("The separate 20-case challenge is unavailable for artifact verification.")
    st.download_button("Download experiment summary", json.dumps(run, indent=2),
                       "experiment-summary.json", mime="application/json")


def _evidence_evaluation(phase: int) -> None:
    st.subheader(f"Phase {phase} Evidence Processing Experiments")
    directory = RESULTS / f"phase{phase}_gpu"
    try:
        result = (load_export if phase == 6 else load_phase7)(directory)
    except (OSError, ValueError, KeyError, TypeError):
        st.warning(f"The saved Phase {phase} export is missing or failed validation.")
        return
    names = dict(zip(METHODS, ("Full passages", "Sentence selection", "Bounded context", "Context + deduplication")))
    datasets = dict(zip(DATASETS, ("Synthetic development", "Source-TRAIN pairs")))
    if phase == 7:
        names, datasets = METHOD_NAMES, DATASET_NAMES
    methods = tuple(names)
    st.caption("Saved Colab inference on reused development data. The 30 source-TRAIN pairs include weak-neutral "
               "labels. The 60 synthetic cases and the source-TRAIN pairs do not establish independent validation.")
    dataset = st.selectbox(f"Phase {phase} dataset", list(datasets), format_func=datasets.__getitem__)
    rows = []
    for method in methods:
        score = result["metrics"][method][dataset]
        rows.append({"Method": names[method], "Samples": score["samples"], "Accuracy": score["accuracy"],
                     "Macro precision": score["macro_precision"], "Macro recall": score["macro_recall"],
                     "Macro-F1": score["macro_f1"], "NEI recall": score["nei_recall"],
                     "False support": score["false_support_rate_among_gold_non_support"],
                     "False refutation": score["false_refutation_rate_among_gold_non_refute"]})
    _table([{key: f"{value:.2%}" if isinstance(value, float) else value for key, value in row.items()} for row in rows])
    if px:
        figure = px.bar(pd.DataFrame(rows), x="Method", y="Accuracy", range_y=[0, 1],
                        title="Accuracy by evidence processing method")
        figure.update_yaxes(tickformat=".0%")
        _chart(figure, f"phase{phase}-accuracy")
    method = st.selectbox(f"Phase {phase} method details", methods, format_func=names.__getitem__)
    score = result["metrics"][method][dataset]
    _table([{"Class": label, **score["per_class"][label]} for label in LABELS])
    matrix = score["confusion_matrix"]
    st.caption("Confusion matrix. Rows are actual verdicts and columns are predicted verdicts.")
    _table([{"Actual": label, **dict(zip(LABELS, row))} for label, row in zip(LABELS, matrix)])
    if px:
        _chart(px.imshow(matrix, x=LABELS, y=LABELS, text_auto=True, aspect="auto",
                         labels={"x": "Predicted", "y": "Actual", "color": "Count"}), f"phase{phase}-matrix")

    st.subheader("Opposing votes and GPU measurements")
    _table([{"Method": names[key], "Reference positives": values["synthetic_conflict_reference_positive"],
             "Structural negatives": values["synthetic_conflict_reference_negative"],
             "Opposing-vote recall": values["opposing_vote_conflict_recall"],
             "False conflict rate": values["opposing_vote_false_conflict_rate"]}
            for key in methods for values in [result["metrics"][key][dataset]]])
    st.caption("Conflict rates use six analyst-labeled synthetic pairs and single-passage structural negatives. "
               "TRAIN pairs have no conflict reference. Authored controls, when selected, use their explicit pair labels. "
               "False support and false refutation use the respective "
               "gold non-support and non-refute cases as denominators.")
    _table([{"Method": names[key], "GPU elapsed (s)": row["seconds_including_regression_case"],
             "Mean case (ms)": row["latency_seconds_per_case_mean"] * 1000, "NLI forwards": row["forwards"],
             "Reused pairs": row["reused_pairs"], "Peak CUDA allocated (MiB)": row["peak_cuda_allocated_bytes"] / 2**20,
             "Peak CUDA reserved (MiB)": row["peak_cuda_reserved_bytes"] / 2**20,
             "Peak process RSS (MiB)": row["peak_sampled_process_rss_bytes"] / 2**20,
             "Minimum host available (MiB)": row["min_sampled_host_available_bytes"] / 2**20}
            for key in methods for row in [result["performance"][key]]])
    st.caption(f"Recorded on {result['environment']['device']}. Measurements cover supplied-evidence scoring "
               "and provide no demonstrated overall latency improvement. Windows CPU performance is a separate measurement.")

    st.subheader("Risedronate regression and controlled ablations")
    _table([{"Method": names[key], "Verdict": run["prediction"], "Opposing votes": run["opposing"],
             "Chunk": item["id"], "Scored sentences": ", ".join(map(str, item["scored_indices"])),
             "Tokens": item["pair_tokens"], **item["probabilities"]}
            for key in methods for run in [result["risedronate"][key]] for item in run["evidence"]])
    _table([{"Chunk": key, "Score": name.replace("_", " "), "Recorded GPU": row["actual"],
             "Prior rounded reference": row["reported"], "Delta": row["delta"]}
            for key, checks in result["risedronate_reference"]["score_checks"].items() for name, row in checks.items()])
    _table([{"Ablation": row["variant"].replace("_", " "), "Source": row["source_id"],
             "Tokens": row["pair_tokens"], **row["probabilities"]} for row in result["ablations"]])
    st.caption("The replay reproduced the opposing votes. Dosage wording and surrounding treatment arms affected "
               "this example. These exploratory findings do not establish a general cause of NLI errors.")
    if phase == 7:
        st.subheader("Paired outcomes and normalization")
        st.caption("Authored robustness cases are synthetic controls. Paired changes are measured against full passages.")
        _table([{"Method": names[key], **{label.replace("_", " "): ", ".join(ids) or "None"
                                       for label, ids in result["paired"][key][dataset].items()}} for key in methods])
        records = result["predictions"][method][dataset]
        by_id = {row["id"]: row for row in records}
        case = by_id[st.selectbox("Phase 7 case", tuple(by_id))]
        st.caption(f"Expected: {case['gold']} | Raw prediction: {case['prediction']} | Review required: {case['unresolved_review']}")
        st.text(case["hypothesis"])
        _table([{"Input": "Claim", **edit} for edit in case["hypothesis_transformations"]] +
               [{"Input": item["id"], **edit} for item in case["evidence"] for edit in item["transformations"]])
        with st.expander("Original and scored evidence"):
            st.json(case["evidence"])
    filename = f"phase{phase}_gpu_results.json"
    st.download_button(f"Download Phase {phase} GPU results", (directory / filename).read_bytes(),
                       filename, mime="application/json")


def evaluation_page(results_available: bool) -> None:
    st.header("Evaluation")
    view = st.radio("Evaluation view", ("Production benchmarks", "Colab experiments", "Phase 6 Evidence Processing Experiments", "Phase 7 Evidence Processing Experiments", "Performance and limitations"),
                    horizontal=True)
    if view == "Colab experiments":
        _colab_evaluation()
        return
    if view == "Phase 6 Evidence Processing Experiments":
        _evidence_evaluation(6)
        return
    if view == "Phase 7 Evidence Processing Experiments":
        _evidence_evaluation(7)
        return
    if view == "Performance and limitations":
        st.subheader("Windows CPU benchmark")
        st.caption("Recorded in Batch 3 on a host with 7.41 GiB visible RAM. Same offline claim, four CPU threads.")
        _table([{"Measurement": label, "Batch 2": before, "Batch 3": after} for label, before, after in (
            ("Cold latency (s)", 25.97, 24.78), ("Median of five warm runs (s)", 2.29, 2.20),
            ("Peak process working set (GiB)", 2.65, 2.43),
        )])
        st.caption("Two-session Chrome testing stopped below 0.38 GiB available system RAM. Concurrent use remains unqualified.")
        st.subheader("Research limitations and model selection")
        st.write("Configuration A improved gold-evidence classification and reduced NEI recall on retrieved evidence. "
                 "The production profile retains pretrained DeBERTa and its existing TRAIN settings.")
        st.write("Weak neutral training labels and possible overlap limit interpretation. "
                 "The strict subset reduces known overlap but does not establish that leakage is absent. "
                 "Automatic scope alignment remains unvalidated.")
        st.caption("The separate 20-case challenge is unavailable for artifact verification.")
        st.caption("Engineering readiness and automated test counts measure project delivery. They are separate from model accuracy.")
        error_result = RESULTS / "error_analysis.md"
        if error_result.is_file():
            with st.expander("Saved production error analysis"):
                st.markdown(error_result.read_text(encoding="utf-8-sig"))
        return
    st.subheader("Production verification profile")
    st.caption("Pretrained DeBERTa-v3-base · SciFact corpus · BGE-M3 with FAISS · MiniLM reranking · TRAIN thresholds.")
    st.caption("Production uses a separate retrieval pipeline, aggregation profile, and evaluation sample from Colab TF-IDF.")
    if not results_available:
        st.warning("results/ not found.")
    if px is None:
        st.warning("Plotly is unavailable. Charts require Plotly.")
    _retrieval()
    _gold()
    st.subheader("Retrieval-to-verdict claim verification")
    st.caption(
        "These runs measure claim verification after retrieval. Macro-F1 gives every verdict equal weight "
        "by averaging their F1 scores. Precision asks how often a predicted verdict is correct. "
        "Recall asks how often the system finds a verdict when the label is present. "
        "NEI recall is the share of claims labeled Not enough info that the system correctly marks as NEI."
    )
    runs = list_e2e_runs(RESULTS)
    if runs:
        labels = {}
        for path in runs:
            label = RUN_NAMES.get(path.name, path.stem.removeprefix("e2e_").replace("_", " ").capitalize())
            result = load_json(path, {"evaluated_claims": E2E_FIELDS["evaluated_claims"]})
            if result.data is not None:
                label += f" (n={result.data['evaluated_claims']})"
            if path.name == FINAL_RUN:
                label += " · Headline result"
            labels[path] = label
        default = next((path for name in (FINAL_RUN, PILOT_RUN) for path in runs if path.name == name), runs[0])
        first = st.selectbox("Evaluation run", runs, index=runs.index(default), format_func=labels.__getitem__)
        others = [path for path in runs if path != first]
        second = st.selectbox("Compare with", [None, *others],
                              format_func=lambda path: labels[path] if path else "No comparison")
        if second is not None:
            left, right = st.columns(2)
            with left:
                _e2e_run(first, labels[first])
            with right:
                _e2e_run(second, labels[second])
        else:
            _e2e_run(first, labels[first])
    else:
        st.info("No e2e_*.json runs found.")

    st.subheader("Node latency")
    st.caption("Elapsed time per pipeline step for the latest run in this session.")
    state = st.session_state.get("report_state")
    if state is None or not state.timings:
        st.info("No graph run with timings in this session.")
    elif px:
        frame = pd.DataFrame(state.timings.items(), columns=["Node", "Seconds"])
        st.caption(_sample(1))
        _chart(px.bar(frame, x="Node", y="Seconds", title="Latest session run",
                      color_discrete_sequence=SERIES_COLORS), "node-latency")
    else:
        st.caption(_sample(1))
        _table([{"Node": node, "Seconds": seconds} for node, seconds in state.timings.items()])


def _select_example(question: str) -> None:
    st.session_state.navigation = "Verify"
    st.session_state.verification_mode = "research"
    st.session_state.research_question = question


def _sidebar(checks: Readiness | None) -> str:
    with st.sidebar:
        page = st.radio("Navigation", ["Verify", "Evaluation", "About"], key="navigation")
        st.divider()
        st.subheader("System status")
        if checks:
            st.text(f"Local verification · {'Blocked' if checks.blockers else 'Artifacts found'}")
            if checks.provider != "unavailable":
                provider_status = "Setup required" if checks.provider_issue else "Configured"
                st.text(f"{checks.provider.title()} · {provider_status}")
        st.divider()
        st.subheader("Example questions")
        for question in EXAMPLES:
            st.button(question, on_click=_select_example, args=(question,), use_container_width=True)
    return page


def about_page() -> None:
    st.header("About")
    st.write(
        "FactCheck AI plans a research question, retrieves SciFact evidence, drafts an answer, "
        "and verifies individual claims before checking citations and potential conflicts."
    )
    st.subheader("Pipeline")
    try:
        workflow = (ROOT / "docs" / "workflow.mmd").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        st.warning("The workflow diagram is unavailable.")
    else:
        steps = [line.split("-->", 1)[1].strip() for line in workflow.splitlines() if "-->" in line]
        if steps:
            st.text("Start → " + " → ".join(STEPS.get(step, step.title()) for step in steps))
        else:
            st.warning("The workflow diagram has no steps.")
    st.subheader("Models and dataset")
    st.markdown(
        "- **Retrieval:** BAAI/bge-m3 embeddings and a FAISS index over SciFact passages.\n"
        "- **Reranking:** Configurable cross-encoder. Saved MiniLM evaluations use "
        "`cross-encoder/ms-marco-MiniLM-L-6-v2`.\n"
        "- **Verification:** Zero-shot DeBERTa-v3-base NLI.\n"
        "- **Research and drafting:** Gemini when selected in the local configuration.\n"
        "- **Dataset:** SciFact scientific claims and corpus abstracts."
    )
    st.subheader("Limitations")
    st.markdown(
        "- Retrieval is limited to the SciFact corpus. Public SciFact test labels are unavailable.\n"
        "- Small evaluation samples have wide confidence intervals. Gold evidence and retrieved "
        "evidence measure different conditions.\n"
        "- LLM answers can vary across runs. Conflict and citation checks were tested primarily "
        "with synthetic examples and unit tests.\n"
        "- Verdicts and potential conflicts are automated and require human review for consequential use."
    )


def main() -> None:
    st.set_page_config(page_title=TITLE, page_icon="🔎", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)
    st.title(TITLE)
    st.caption("Verify research claims against SciFact evidence and inspect benchmark results.")
    checks = startup_checks() if st.session_state.get("navigation", "Verify") == "Verify" else None
    if "research_question" in st.session_state:
        # Retain the input when the Verify widget is absent on another page.
        st.session_state.research_question = st.session_state.research_question
    page = _sidebar(checks)
    if page == "Verify":
        verify_page(checks if checks is not None else startup_checks())
    elif page == "Evaluation":
        evaluation_page(RESULTS.is_dir())
    else:
        about_page()


if __name__ == "__main__":
    main()
