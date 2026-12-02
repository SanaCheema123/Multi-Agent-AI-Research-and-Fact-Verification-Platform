"""Orchestrate the research workflow using LangGraph."""

from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from src.agents.claim_extractor import extract_claims
from src.agents.drafter import draft_answer
from src.evidence_facet_extraction import extract_evidence_facets
from src.agents.planner import (
    DeterministicFallbackPlan, ResearchPlanResponse, plan_research_question,
)
from src.agents.structured import LLMValidationError
from src.evidence_eligibility import EvidenceCandidate, assess_evidence_eligibility
from src.question_answerability import assess_question_answerability
from src.citation.validator import validate_draft
from src.citation.source_metadata import resolve_pmid
from src.config import REPO_ROOT, Settings, load_benchmark_settings
from src.inference import InferenceRun, active_run
from src.llm_client import LLMError
from src.pipeline import EVIDENCE_LIMIT, verify_one_claim
from src.report import render_report
from src.retrieval.search import embed_texts, rerank, search
from src.schemas import (
    ClaimEvidenceLink, ClaimResult, ClaimTrace, ConflictAnalysis, DraftState, Evidence,
    EvidenceEligibilityAssessment, EvidenceExtractionDiagnostic, EvidenceSourceIdentity,
    EvidenceSourceTrace, NodeError, NodeStatus,
    ReportState, VerificationProfile,
)
from src.verification.contradiction import detect_conflicts, opposing_passages
from src.verification.nli import decide_verdict

Updates = dict[str, Any]
Operation = Callable[[ReportState, Settings], Updates | None]


def _error(node: str, error: Exception, settings: Settings, item: str = "") -> NodeError:
    message = f"{item}{error}"
    for secret in (settings.gemini_api_key, settings.groq_api_key):
        if secret and secret.get_secret_value():
            message = message.replace(secret.get_secret_value(), "[REDACTED]")
    return NodeError(node=node, error_type=type(error).__name__, message=message)


def _planner(state: ReportState, settings: Settings) -> Updates | None:
    if state.mode == "claim":
        return None
    result = plan_research_question(state.question)
    planned = (
        result if isinstance(result, (ResearchPlanResponse, DeterministicFallbackPlan))
        else ResearchPlanResponse.model_validate(result)
    )
    if planned.research_question_spec.original_question != state.question:
        raise LLMValidationError(
            "ResearchQuestionSpec original_question did not exactly match the graph question."
        )
    return {
        "sub_questions": planned.sub_questions,
        "research_question_spec": planned.research_question_spec,
        "research_question_spec_status": "available",
        "planner_source": planned.planner_source,
        "planner_fallback_reason": getattr(planned, "planner_fallback_reason", None),
    }


def _retrieve(state: ReportState, settings: Settings) -> Updates:
    chunks = {}
    queries = {}
    errors = []
    for number, query in enumerate(state.sub_questions or [state.question], 1):
        try:
            candidates = search(query, k=settings.retrieval_pool_size, settings=settings)
        except Exception as error:
            errors.append(_error("retrieve", error, settings, f"Query {number}: "))
            continue
        try:
            ranked = rerank(query, candidates, top_n=EVIDENCE_LIMIT, settings=settings)
        except Exception as error:
            errors.append(_error("retrieve", error, settings, f"Query {number}: reranking failed. Used FAISS order. "))
            ranked = candidates[:EVIDENCE_LIMIT]
        evidence = [Evidence.model_validate(item) for item in ranked]
        for item in evidence:
            chunks.setdefault(item.chunk_id, item)
            queries.setdefault(item.chunk_id, [])
            if query not in queries[item.chunk_id]:
                queries[item.chunk_id].append(query)
    return {"evidence_chunks": list(chunks.values()), "retrieval_queries": queries,
            "errors": errors, "usable": bool(chunks)}


def _extract_evidence_facets(state: ReportState, settings: Settings) -> Updates | None:
    """Extract facets independently for the already retrieved passages only."""
    traces = []
    errors = []
    assessment_status = "awaiting_eligibility" if state.research_question_spec is not None else "spec_unavailable"
    for evidence in state.evidence_chunks:
        identity = None
        try:
            identity = EvidenceSourceIdentity(
                source_key=f"passage:{evidence.doc_id}:{evidence.evidence_id}:{evidence.chunk_id}",
                identity_level="passage",
                document_ids=[evidence.doc_id], evidence_ids=[evidence.evidence_id],
                chunk_ids=[evidence.chunk_id],
            )
            candidate = extract_evidence_facets(
                evidence.text, identity, question_spec=state.research_question_spec,
            )
            traces.append(EvidenceSourceTrace(
                source_identity=identity,
                document_id=evidence.doc_id, evidence_id=evidence.evidence_id, chunk_id=evidence.chunk_id,
                passage_text=evidence.text,
                question_assessment_status=assessment_status,
                extraction_status="completed",
                observations=candidate.observations,
                eligibility_status="not_assessed",
                passed_to_drafting=False,
            ))
        except Exception as error:
            failure = _error(
                "evidence_facet_extraction", error, settings,
                f"Evidence {evidence.evidence_id}: ",
            )
            errors.append(failure)
            # Identity construction can fail before a typed identity exists. Keep
            # the passage IDs and a readable failure without inventing identity.
            identity_failure = failure.message if identity is None else None
            validation_details = getattr(error, "validation_details", ())
            extraction_diagnostics = [EvidenceExtractionDiagnostic(
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                location=list(detail.path),
                error_type=detail.error_type,
                message=detail.message,
                attempt=detail.attempt,
            ) for detail in validation_details]
            traces.append(EvidenceSourceTrace(
                source_identity=identity if identity_failure is None else None,
                document_id=evidence.doc_id, evidence_id=evidence.evidence_id, chunk_id=evidence.chunk_id,
                identity_failure=identity_failure,
                passage_text=evidence.text,
                question_assessment_status=assessment_status,
                extraction_status="failed",
                extraction_failure=failure.message,
                extraction_diagnostics=extraction_diagnostics,
                extraction_diagnostics_truncated=getattr(
                    error, "validation_details_truncated", 0
                ),
                eligibility_status="not_assessed",
                passed_to_drafting=False,
            ))
    completed = sum(trace.extraction_status == "completed" for trace in traces)
    if not state.evidence_chunks:
        extraction_status = "no_usable_evidence" if state.research_question_spec is not None else "not_applicable"
    elif completed == len(traces):
        extraction_status = "completed"
    elif completed:
        extraction_status = "partial"
    else:
        extraction_status = "failed"
    return {"evidence_source_traces": traces, "evidence_extraction_status": extraction_status,
            "evidence_extraction_mode": (
                "phase2_spec" if state.research_question_spec is not None else
                "phase2_unavailable" if state.research_question_spec_status == "unavailable" else
                "legacy_no_spec"
            ),
            "errors": errors, "usable": bool(completed)}


def _assess_evidence_eligibility(state: ReportState, settings: Settings) -> Updates | None:
    """Assess each extracted passage independently and decide its draft use."""
    evidence_by_id = {item.evidence_id: item for item in state.evidence_chunks}
    traces = []
    errors = []
    for trace in state.evidence_source_traces:
        trace_evidence_ids = (trace.source_identity.evidence_ids if trace.source_identity
                              else [trace.evidence_id] if trace.evidence_id else [])
        evidence = next((evidence_by_id[item] for item in trace_evidence_ids if item in evidence_by_id), None)
        if state.research_question_spec is None and state.research_question_spec_status == "not_run":
            traces.append(trace.model_copy(update={
                "question_assessment_status": "spec_unavailable",
                "eligibility_status": "not_assessed",
                "eligibility_reasons": ["ResearchQuestionSpec is unavailable; retained legacy draft behavior."],
                "eligibility_failure": None,
                "passed_to_drafting": True,
                "draft_decision": "included_legacy_unassessed",
                "draft_decision_reason": "Included under legacy behavior because the question specification is unavailable.",
            }))
            continue
        if state.research_question_spec is None:
            reason = "ResearchQuestionSpec is unavailable after Phase 2 planning; evidence was excluded from drafting."
            traces.append(trace.model_copy(update={
                "question_assessment_status": "spec_unavailable",
                "eligibility_status": "not_assessed",
                "eligibility_reasons": [reason],
                "eligibility_failure": reason,
                "passed_to_drafting": False,
                "draft_decision": "excluded_unresolved",
                "draft_decision_reason": reason,
            }))
            continue
        if trace.extraction_status != "completed" or evidence is None:
            reason = (trace.identity_failure or trace.extraction_failure or "Facet extraction did not complete; excluded from research drafting."
                      if trace.extraction_status != "completed" else
                      "Retrieved passage was unavailable during eligibility assessment; excluded from research drafting.")
            traces.append(trace.model_copy(update={
                "question_assessment_status": "extraction_unavailable",
                "eligibility_status": "not_assessed",
                "eligibility_reasons": [reason],
                "eligibility_failure": None,
                "passed_to_drafting": False,
                "draft_decision": "excluded_unresolved",
                "draft_decision_reason": reason,
            }))
            continue

        try:
            candidate = EvidenceCandidate(
                source_identity=trace.source_identity,
                document_id=evidence.doc_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                observations=trace.observations,
                passage_text=trace.passage_text,
            )
            assessment = assess_evidence_eligibility(state.research_question_spec, candidate)
        except Exception as error:
            failure = _error(
                "eligibility_assessment", error, settings,
                f"Evidence {trace.evidence_id or (trace.source_identity.evidence_ids[0] if trace.source_identity else 'unknown')}: ",
            )
            errors.append(failure)
            traces.append(trace.model_copy(update={
                "question_assessment_status": "eligibility_failed",
                "eligibility_status": "not_assessed",
                "eligibility_reasons": [],
                "eligibility_failure": failure.message,
                "passed_to_drafting": False,
                "draft_decision": "excluded_unresolved",
                "draft_decision_reason": "Excluded because eligibility assessment failed; compatibility is unknown.",
            }))
            continue

        facet_reasons = [
            f"{item.facet} ({item.status}): {item.reason}"
            for item in assessment.facet_assessments
            if item.status != "match" and item.reason
        ]
        facet_detail = "; ".join(facet_reasons)
        if assessment.status == "compatible":
            passed = True
            decision = "included_compatible"
            draft_reason = "Included because the assessor marked this passage compatible."
        elif assessment.status == "incompatible":
            passed = False
            decision = "excluded_incompatible"
            draft_reason = (
                f"Excluded because the assessor marked this passage incompatible. "
                f"{facet_detail or assessment.reason or ''}"
            ).strip()
        else:
            passed = False
            decision = "excluded_unresolved"
            draft_reason = (
                f"Excluded because eligibility is {assessment.status}, not confirmed compatible. "
                f"{facet_detail or assessment.reason or ''}"
            ).strip()
        traces.append(trace.model_copy(update={
            "question_assessment_status": "eligibility_assessed",
            "facet_assessments": assessment.facet_assessments,
            "eligibility_status": assessment.status,
            "eligibility_reasons": ([assessment.reason] if assessment.reason else [])
            + [item.reason for item in assessment.facet_assessments if item.reason],
            "eligibility_failure": None,
            "passed_to_drafting": passed,
            "draft_decision": decision,
            "draft_decision_reason": draft_reason,
        }))
    assessed = any(trace.question_assessment_status in {
        "eligibility_assessed", "spec_unavailable", "extraction_unavailable",
    } for trace in traces)
    claim_extraction_evidence = [
        evidence for evidence in state.evidence_chunks
        if any(
            trace.extraction_status == "completed"
            and trace.source_identity is not None
            and trace.question_assessment_status == "eligibility_assessed"
            and trace.eligibility_status == "compatible"
            and trace.passed_to_drafting
            and trace.draft_decision == "included_compatible"
            and trace.source_identity.document_ids == [evidence.doc_id]
            and trace.source_identity.evidence_ids == [evidence.evidence_id]
            and trace.source_identity.chunk_ids == [evidence.chunk_id]
            and trace.passage_text == evidence.text
            for trace in traces
        )
    ]
    return {
        "evidence_source_traces": traces,
        "claim_extraction_evidence_chunks": claim_extraction_evidence,
        "errors": errors,
        "usable": assessed,
    }


def _drafter(state: ReportState, settings: Settings) -> Updates | None:
    if state.mode == "research" and state.research_question_spec_status == "unavailable":
        return None
    if state.research_question_spec is not None:
        allowed_passages = {
            (trace.source_identity.document_ids[0], evidence_id, trace.source_identity.chunk_ids[0], trace.passage_text)
            for trace in state.evidence_source_traces
            if trace.source_identity is not None and trace.passed_to_drafting
            and trace.extraction_status == "completed"
            and trace.question_assessment_status == "eligibility_assessed"
            and trace.eligibility_status == "compatible"
            and trace.draft_decision == "included_compatible"
            for evidence_id in trace.source_identity.evidence_ids
        }
        evidence_chunks = [item for item in state.evidence_chunks
                           if (item.doc_id, item.evidence_id, item.chunk_id, item.text) in allowed_passages]
    elif state.research_question_spec_status != "not_run":
        # A missing typed spec after planner failure is not a legacy run.
        evidence_chunks = []
    elif state.evidence_source_traces:
        allowed_passages = set()
        for trace in state.evidence_source_traces:
            if not trace.passed_to_drafting or trace.draft_decision != "included_legacy_unassessed":
                continue
            if trace.source_identity is not None and len(trace.source_identity.document_ids) == 1 \
                    and len(trace.source_identity.evidence_ids) == 1 and len(trace.source_identity.chunk_ids) == 1:
                allowed_passages.add((
                    trace.source_identity.document_ids[0], trace.source_identity.evidence_ids[0],
                    trace.source_identity.chunk_ids[0], trace.passage_text,
                ))
            else:
                allowed_passages.add((trace.document_id, trace.evidence_id, trace.chunk_id, trace.passage_text))
        evidence_chunks = [item for item in state.evidence_chunks
                           if (item.doc_id, item.evidence_id, item.chunk_id, item.text) in allowed_passages]
    else:
        # Compatibility for state created before the source-level extraction trace existed.
        evidence_chunks = state.evidence_chunks
    if not evidence_chunks or _provider_failed(state):
        return None
    try:
        draft = draft_answer(state.question, evidence_chunks)
    except (LLMError, LLMValidationError) as error:
        failure = _error("drafter", error, settings)
        return {
            "draft": DraftState(status="failed", error_type=failure.error_type),
            "errors": [failure],
        }
    return {"draft": DraftState(**asdict(draft))}


def _claim_extractor(state: ReportState, settings: Settings) -> Updates | None:
    if _provider_failed(state):
        return None
    if not state.claim_extraction_evidence_chunks:
        return None
    if state.draft and state.draft.answer:
        eligible_chunk_ids = {
            evidence.chunk_id for evidence in state.claim_extraction_evidence_chunks
        }
        eligible_sentences = [
            sentence for sentence in state.draft.sentences
            if sentence.chunk_ids and set(sentence.chunk_ids).issubset(eligible_chunk_ids)
        ]
        if not eligible_sentences:
            return {
                "claims": [],
                "claim_traces": [],
                "claim_origins": {},
                "rejected_claims": [],
                "claim_extraction_status": "skipped_no_eligible_draft_sentences",
                "usable": False,
            }
        extraction = extract_claims(
            "\n".join(sentence.text for sentence in eligible_sentences),
            draft_sentences=eligible_sentences,
        )
    else:
        extraction = extract_claims(evidence_chunks=state.claim_extraction_evidence_chunks)
    return {
        "claims": extraction.claims,
        "claim_extraction_status": "completed",
        "claim_traces": [
            ClaimTrace(claim_id=f"claim-{position:04d}", original_position=position,
                       claim_text=claim)
            for position, claim in enumerate(extraction.claims, 1)
        ],
        "claim_origins": extraction.origins,
        "rejected_claims": [asdict(item) for item in extraction.rejected_claims],
    }


def _relevance_filter(state: ReportState, settings: Settings) -> Updates | None:
    if not state.claims:
        return None
    vectors = embed_texts([state.question, *state.claims], settings=settings)
    similarities = vectors[1:] @ vectors[0]
    ranked = sorted(
        ((claim, float(similarity)) for claim, similarity in zip(state.claims, similarities, strict=True)),
        key=lambda item: item[1], reverse=True,
    )
    eligible = [(claim, score) for claim, score in ranked if score >= settings.relevance_min_sim]
    selected = [claim for claim, _ in eligible[:settings.max_claims]]
    selected_claims = set(selected)
    excluded = [(claim, float(similarity)) for claim, similarity in ranked if claim not in selected_claims]
    score_by_text = dict(ranked)
    eligible_claims = {claim for claim, _ in eligible}
    claim_traces = []
    existing_traces = {trace.claim_text: trace for trace in state.claim_traces}
    for position, claim in enumerate(state.claims, 1):
        trace = existing_traces.get(claim) or ClaimTrace(
            claim_id=f"claim-{position:04d}", original_position=position, claim_text=claim
        )
        is_selected = claim in selected_claims
        if is_selected:
            reason = None
            evaluation_status = "pending"
        elif claim not in eligible_claims:
            reason = f"below_relevance_threshold:{score_by_text[claim]:.6f}<{settings.relevance_min_sim:.6f}"
            evaluation_status = "not_selected"
        else:
            reason = f"maximum_claim_limit:{settings.max_claims}"
            evaluation_status = "not_selected"
        claim_traces.append(trace.model_copy(update={
            "relevance_score": score_by_text[claim],
            "selection_status": "selected" if is_selected else "excluded",
            "exclusion_reason": reason,
            "evaluation_status": evaluation_status,
        }))
    return {
        "claims": selected,
        "claim_traces": claim_traces,
        "off_topic_claims": [claim for claim, _ in excluded],
        "relevance_scores": dict(excluded),
    }


def _verifier(state: ReportState, settings: Settings) -> Updates | None:
    if state.mode == "research" and state.research_question_spec_status == "unavailable":
        return None
    if state.mode == "research" and state.node_status["relevance_filter"] != "done":
        return None
    results = []
    errors = []
    trace_by_text = {trace.claim_text: trace for trace in state.claim_traces}
    updated_traces = {trace.claim_text: trace for trace in state.claim_traces}
    for number, claim in enumerate(state.claims, 1):
        trace = trace_by_text.get(claim)
        claim_id = trace.claim_id if trace is not None else f"claim_{number}"
        if trace is None:
            trace = ClaimTrace(
                claim_id=claim_id, original_position=number, claim_text=claim,
                selection_status="selected", evaluation_status="pending",
                verification_status="pending",
            )
        try:
            result = verify_one_claim(claim, claim_id=claim_id, settings=settings, allow_partial=True)
        except Exception as error:
            errors.append(_error("verifier", error, settings, f"{claim_id}: "))
            result = ClaimResult(
                claim_id=claim_id, claim_text=claim, evidence=[], nli_scores={}, verdict=None,
                confidence=0, nli_model_name=settings.nli_model_name, status="failed",
                reason="Claim verification could not complete.",
                processing_errors=[f"Verification failed ({type(error).__name__})."],
            )
        result = result.model_copy(update={"claim_id": claim_id, "origin": state.claim_origins.get(claim)})
        results.append(result)
        links = [
            _claim_evidence_link(claim_id, evidence, result, state.evidence_source_traces)
            for evidence in result.evidence
        ]
        verification_status = (
            "failed" if result.status == "failed" else
            "partial" if result.status == "partial" else
            "no_evidence" if not result.evidence else "completed"
        )
        updated_traces[claim] = trace.model_copy(update={
            "evaluation_status": result.status,
            "verification_status": verification_status,
            "verification_reason": result.reason,
            "verification_failures": result.processing_errors,
            "evidence": result.evidence,
            "nli_scores": result.nli_scores,
            "verdict": result.verdict,
            "final_verdict": result.displayed_result,
            "nli_evidence_links": links,
        })
        errors.extend(NodeError(node="verifier", error_type="IncompleteVerification", message=f"{claim_id}: {message}")
                      for message in result.processing_errors)
    ordered_traces = [updated_traces.get(trace.claim_text, trace) for trace in state.claim_traces]
    ordered_texts = {trace.claim_text for trace in state.claim_traces}
    ordered_traces.extend(updated_traces[claim] for claim in state.claims if claim not in ordered_texts)
    return {"results": results,
            "claim_traces": ordered_traces,
            "errors": errors,
            "usable": any(result.status == "completed" or result.nli_scores for result in results)} if results else None


def _claim_evidence_link(
    claim_id: str, evidence: Evidence, result: ClaimResult,
    source_traces: list[EvidenceSourceTrace],
) -> ClaimEvidenceLink:
    """Record one exact passage supplied to NLI; never infer identity from other retrievals."""
    identity = None
    try:
        identity = EvidenceSourceIdentity(
            source_key=f"passage:{evidence.doc_id}:{evidence.evidence_id}:{evidence.chunk_id}",
            identity_level="passage", document_ids=[evidence.doc_id],
            evidence_ids=[evidence.evidence_id], chunk_ids=[evidence.chunk_id],
        )
    except Exception:
        # Keep the verifier's raw identifiers below; invalid identity stays unknown.
        pass
    source_trace = next((item for item in source_traces
                         if identity is not None
                         and item.source_identity is not None
                         and item.source_identity == identity
                         and item.passage_text == evidence.text), None)
    eligibility_status = source_trace.eligibility_status if source_trace else "not_assessed"
    eligibility_source = "research_source_trace" if source_trace else "not_assessed"
    scores = result.nli_scores.get(evidence.evidence_id, {})
    failure = next((message for message in result.processing_errors
                    if evidence.evidence_id and evidence.evidence_id in message), None)
    verification_status = "scored" if scores else "failed" if failure else "not_scored"
    return ClaimEvidenceLink(
        claim_id=claim_id, source_identity=identity,
        evidence_ids=[evidence.evidence_id] if evidence.evidence_id else [],
        document_ids=[evidence.doc_id],
        chunk_ids=[evidence.chunk_id], evidence_text=evidence.text,
        verdict=result.verdict, nli_scores=scores,
        eligibility_status=eligibility_status, eligibility_source=eligibility_source,
        verification_status=verification_status, failure=failure,
    )


def _assess_question_answerability(state: ReportState, settings: Settings) -> Updates | None:
    """Run the independent assessor using source-local eligibility and exact NLI links."""
    if state.mode != "research":
        return None
    if state.research_question_spec is None:
        return {
            "question_answerability_assessment": None,
            "question_answerability_assessment_status": "not_assessed",
            "question_answerability_assessment_failure": None,
        }

    assessments = []
    for trace in state.evidence_source_traces:
        if trace.source_identity is None:
            continue
        # Eligibility is meaningful only when passage extraction completed and the
        # eligibility stage recorded an actual decision. Failures remain unresolved.
        assessed = (
            trace.source_identity is not None
            and
            trace.extraction_status == "completed"
            and trace.question_assessment_status == "eligibility_assessed"
            and trace.eligibility_status != "not_assessed"
        )
        assessments.append(EvidenceEligibilityAssessment(
            status=trace.eligibility_status if assessed else "not_assessed",
            question_spec=state.research_question_spec,
            source_identity=trace.source_identity,
            facet_assessments=trace.facet_assessments if assessed else [],
            reason=("; ".join(trace.eligibility_reasons) if assessed else
                    trace.eligibility_failure or trace.extraction_failure
                    or trace.draft_decision_reason or "Source eligibility was not assessed."),
        ))

    supporting_links = []
    for claim_trace in state.claim_traces:
        if claim_trace.verification_status != "completed" or claim_trace.verdict is None:
            continue
        for link in claim_trace.nli_evidence_links:
            source_assessment = next((item for item in assessments
                                      if item.source_identity == link.source_identity), None)
            if (link.source_identity is None or source_assessment is None
                    or link.eligibility_source != "research_source_trace"
                    or link.eligibility_status != source_assessment.status
                    or not link.evidence_ids or link.verification_status != "scored"
                    or not {"entailment", "contradiction", "neutral"}.issubset(link.nli_scores)):
                continue
            # Step 11 retains the original claim-wide verdict on each exact
            # passage link. For source-local answerability, apply the same
            # existing NLI threshold rule to this passage's stored scores only.
            passage_verdict = decide_verdict(
                {link.evidence_ids[0]: link.nli_scores}, settings=settings,
            )
            supporting_links.append(link.model_copy(update={"verdict": passage_verdict}))

    assessment = assess_question_answerability(
        state.question, state.research_question_spec, assessments, supporting_links,
    )
    status = "not_assessed" if assessment.status == "not_assessed" else "completed"
    return {
        "question_answerability_assessment": assessment,
        "question_answerability_assessment_status": status,
        "question_answerability_assessment_failure": None,
    }


def _contradiction(state: ReportState, settings: Settings) -> Updates | None:
    usable = [result for result in state.results if result.nli_scores]
    mixed = {result.claim_id for result in usable if opposing_passages(result, settings)}
    if len(usable) < 2 and not mixed:
        return None
    analysis = ConflictAnalysis()
    conflicts = detect_conflicts(usable, settings=settings, analysis=analysis)
    results = [
        result.model_copy(update={"unresolved_evidence": True})
        if result.claim_id in mixed else result for result in state.results
    ]
    errors = []
    if analysis.failed or analysis.cross_unavailable:
        errors.append(NodeError(node="contradiction", error_type="IncompleteConflictAnalysis",
                                message=f"Failed passage pairs: {analysis.failed}. "
                                        f"Cross-claim analysis unavailable: {analysis.cross_unavailable}."))
    return {"conflicts": conflicts, "results": results, "conflict_analysis": analysis,
            "partial": bool(analysis.budget_skipped or analysis.claims_skipped),
            "usable": bool(analysis.scored), "errors": errors}


def _citation(state: ReportState, settings: Settings) -> Updates | None:
    if not state.draft or not state.draft.answer:
        return None
    checks = validate_draft(state.draft.sentences or state.draft.answer, state.evidence_chunks, settings=settings)
    errors = [
        NodeError(node="citation", error_type="CitationScoringFailed",
                  message=f"Sentence {check.sentence_number}, reference {check.reference}: scoring failed.")
        for check in checks if check.status == "unverified"
    ]
    return {"citation_checks": checks, "errors": errors, "usable": len(checks) > len(errors)}


def _provider_failed(state: ReportState) -> bool:
    isolated_passage_nodes = {"evidence_facet_extraction", "eligibility_assessment"}
    return any(error.error_type == "LLMError" and error.node not in isolated_passage_nodes
               for error in state.errors)


def _report(state: ReportState, settings: Settings) -> Updates:
    started = perf_counter()
    pmids = {}
    if settings.resolve_source_metadata and (state.claim_origins or (state.draft and state.draft.sentences)):
        evidence = {item.chunk_id: item for item in state.evidence_chunks}
        candidates = [result.decisive_evidence for result in state.results]
        candidates.extend(evidence.get(check.chunk_id) for check in state.citation_checks)
        documents = {}
        for item in candidates:
            if item is not None:
                documents.setdefault(item.doc_id, item)
        for item in list(documents.values())[:2]:
            pmid = resolve_pmid(item.title, item.text)
            if pmid:
                pmids[item.doc_id] = pmid
    run = active_run.get()
    citation_status, citation_skip_reason = _citation_status(state)
    question_answerability = _question_answerability(state)
    results_by_id = {result.claim_id: result for result in state.results}
    claim_traces = [
        trace.model_copy(update={
            "final_verdict": (results_by_id[trace.claim_id].displayed_result
                              if trace.claim_id in results_by_id else None)
        })
        for trace in state.claim_traces
    ]
    completed = state.model_copy(update={"node_status": {**state.node_status, "report": "done"},
                                         "source_pmids": pmids,
                                         "claim_traces": claim_traces,
                                         "citation_status": citation_status,
                                         "citation_skip_reason": citation_skip_reason,
                                         "question_answerability": question_answerability,
                                         "inference_counts": dict(run.counts) if run else {}})
    # Time a render before embedding that measurement in the final Markdown.
    render_report(completed)
    timing = perf_counter() - started
    completed.timings = {**state.timings, "report": timing}
    return {"report_markdown": render_report(completed), "timings": completed.timings, "source_pmids": pmids,
            "claim_traces": claim_traces,
            "citation_status": citation_status, "citation_skip_reason": citation_skip_reason,
            "question_answerability": question_answerability}


def _citation_status(state: ReportState) -> tuple[str, str | None]:
    if state.node_status.get("citation") == "done":
        return "completed", None
    if state.node_status.get("citation") == "failed":
        return "failed", "citation_check_failed"
    if state.node_status.get("citation") == "partial":
        return "failed", "citation_check_incomplete"
    if state.mode == "claim":
        return "skipped", "direct_claim_mode"
    if state.node_status.get("drafter") == "failed":
        return "skipped", "draft_generation_failed"
    if not state.draft:
        return "skipped", "no_draft_recorded"
    return "skipped", f"draft_{state.draft.status}_has_no_answer"


def _question_answerability(state: ReportState) -> str:
    if not state.draft:
        return "draft_failed" if state.node_status.get("drafter") == "failed" else "not_assessed"
    if state.draft.status == "ok" and state.draft.answer:
        return "answer_provided"
    if state.draft.status == "insufficient_evidence":
        return "insufficient_evidence"
    return "draft_failed"


OPERATIONS: dict[str, Operation] = {
    "planner": _planner,
    "retrieve": _retrieve,
    "evidence_facet_extraction": _extract_evidence_facets,
    "eligibility_assessment": _assess_evidence_eligibility,
    "drafter": _drafter,
    "claim_extractor": _claim_extractor,
    "relevance_filter": _relevance_filter,
    "verifier": _verifier,
    "contradiction": _contradiction,
    "question_answerability_assessment": _assess_question_answerability,
    "citation": _citation,
    "report": _report,
}


def _initial_state(question: str, settings: Settings) -> ReportState:
    return ReportState(
        question=question,
        node_status=dict.fromkeys(OPERATIONS, "pending"),
        verification_profile=VerificationProfile(
            reranker=settings.reranker_model_name if settings.use_reranker else None,
            nli_model=settings.nli_model_name,
            pool_size=settings.retrieval_pool_size,
            support_threshold=settings.support_threshold,
            refute_threshold=settings.refute_threshold,
        ),
    )


def _run_node(state: ReportState, *, name: str, operation: Operation, settings: Settings) -> Updates:
    started = perf_counter()
    state = state.model_copy(update={"node_status": {**state.node_status, name: "running"}})
    try:
        output = None if state.mode == "claim" and name not in {"verifier", "contradiction"} else operation(state, settings)
        status: NodeStatus = "skipped" if output is None else "done"
        updates = output if output is not None else {}
        if output is None and state.mode == "claim" and name == "evidence_facet_extraction":
            updates.update(evidence_extraction_status="not_applicable",
                           evidence_extraction_mode="not_applicable")
        errors = updates.pop("errors", [])
        usable = updates.pop("usable", False)
        if (output is None and name == "claim_extractor" and state.mode == "research"
                and not state.claim_extraction_evidence_chunks):
            updates.update(
                claims=[], claim_traces=[], claim_origins={}, rejected_claims=[],
                claim_extraction_status="skipped_no_eligible_evidence",
            )
        if updates.pop("partial", False):
            status = "partial"
        timings = updates.pop("timings", {**state.timings, name: perf_counter() - started})
        if errors:
            status = "partial" if usable else "failed"
    except Exception as error:
        updates = {}
        errors = [_error(name, error, settings)]
        status = "failed"
        timings = {**state.timings, name: perf_counter() - started}
        if name == "planner":
            updates.update(
                planner_source="failed",
                planner_fallback_reason=None,
                research_question_spec=None,
                research_question_spec_status="unavailable",
                sub_questions=[],
            )
        elif name == "question_answerability_assessment":
            updates.update(
                question_answerability_assessment=None,
                question_answerability_assessment_status="failed",
                question_answerability_assessment_failure=(
                    f"Assessment failed ({type(error).__name__}): "
                    f"{_error(name, error, settings).message}"
                ),
            )
        elif name == "citation":
            updates.update(citation_status="failed", citation_skip_reason="citation_check_failed")
        elif name == "relevance_filter":
            updates["claim_traces"] = [trace.model_copy(update={
                "selection_status": "excluded",
                "exclusion_reason": f"relevance_filter_failed:{type(error).__name__}",
                "evaluation_status": "not_selected",
            }) for trace in state.claim_traces]
    return {
        **updates,
        "errors": [*state.errors, *errors],
        "node_status": {**state.node_status, name: status},
        "timings": timings,
    }


def run(question: str, *, mode: Literal["research", "claim"] = "research",
        on_progress: Callable[[str, str], None] | None = None) -> ReportState:
    """Run all workflow nodes sequentially in the current process."""
    question = question.strip()
    if not question:
        raise ValueError("Workflow requires a non-empty question.")
    try:
        from langgraph.graph import END, START, StateGraph
    except ModuleNotFoundError as error:
        if error.name != "langgraph":
            raise
        raise RuntimeError("Stage 6 requires the langgraph package from requirements.txt.") from None

    settings = load_benchmark_settings()
    import torch

    if torch.get_num_threads() != settings.cpu_threads:
        torch.set_num_threads(settings.cpu_threads)
    workflow = StateGraph(ReportState)
    previous = START
    for name, operation in OPERATIONS.items():
        workflow.add_node(name, partial(_run_node, name=name, operation=operation, settings=settings))
        workflow.add_edge(previous, name)
        previous = name
    workflow.add_edge(previous, END)
    initial = _initial_state(question, settings)
    initial.mode = mode
    if mode == "claim":
        initial.claims = [question]
    graph = workflow.compile()
    telemetry = InferenceRun()
    token = active_run.set(telemetry)
    try:
        if on_progress is None:
            state = graph.invoke(initial.model_dump())
        else:
            previous = initial.node_status.copy()
            for state in graph.stream(initial.model_dump(), stream_mode="values"):
                for name, status in state["node_status"].items():
                    if previous.get(name) != status:
                        on_progress(name, status)
                previous = state["node_status"].copy()
                next_node = next((name for name, status in previous.items() if status == "pending"), None)
                if next_node and (mode == "research" or next_node in {"verifier", "contradiction"}):
                    on_progress(next_node, "running")
    finally:
        active_run.reset(token)
    result = ReportState.model_validate(state)
    result.inference_counts = dict(telemetry.counts)
    return result


def export_mermaid(path: Path | None = None) -> Path:
    """Write the same sequential connections used by the graph builder."""
    target = path if path is not None else REPO_ROOT / "docs" / "workflow.mmd"
    names = ["start", *OPERATIONS, "finish"]
    connections = [f"    {left} --> {right}" for left, right in zip(names, names[1:])]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(["flowchart TD", *connections, ""]), encoding="utf-8")
    return target
