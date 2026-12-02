"""Render workflow state as a standalone Markdown report."""

import json
import re
from datetime import datetime, timezone
from string import punctuation

from src.citation.source_metadata import pubmed_url
from src.config import REPO_ROOT
from src.schemas import Evidence, ReportState, VerificationProfile

CITATION_ISSUES = {"citation_mismatch", "unresolvable", "unverified", "missing_reference"}
CITATION_LABELS = {"supported": "Supported", "citation_mismatch": "Unsupported",
                   "unresolvable": "Invalid reference", "missing_reference": "Missing reference",
                   "unverified": "Processing failure", "metadata_only": "Metadata only"}
MARKDOWN_PUNCTUATION = re.compile(f"[{re.escape(punctuation)}]")
LIMITATIONS = """- Evidence retrieval is limited to the SciFact corpus.
- Dev30 was a pilot. The final evaluation used a separate held-out dev slice. SciFact test labels are not public.
- NLI uses zero-shot DeBERTa-v3-base.
- LLM output can vary from run to run.
- Conflict and citation detectors were tested mostly with synthetic examples and unit tests.
- Verdicts are automated and cannot substitute for expert review."""


def _text(value: object) -> str:
    """Collapse whitespace and encode Markdown punctuation in untrusted text."""
    return MARKDOWN_PUNCTUATION.sub(
        lambda match: f"&#{ord(match[0])};", " ".join(str(value).split())
    )


def _score(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value:.3f}"


def claim_evidence_display(link: object | None) -> dict[str, str]:
    """Describe claim NLI evidence without inferring question eligibility.

    Missing fields in older traces are treated as not assessed. A passage is
    marked eligible only when its status came from an exact research trace.
    """
    status = getattr(link, "eligibility_status", None) or "not_assessed"
    source = getattr(link, "eligibility_source", None) or "not_assessed"
    assessed = source == "research_source_trace"
    eligible = status == "compatible" and assessed
    if eligible:
        note = "Eligible to support a research-question finding (matched research eligibility trace)."
    elif status == "not_assessed":
        note = ("NLI verification result only; research-question eligibility not assessed; "
                "not a confirmed question-eligible finding.")
    else:
        note = "Not eligible to support a research-question finding under the recorded status."
    provenance = ("Matched initial research passage and eligibility trace" if assessed else
                  "Claim-verification retrieval with no matching research eligibility trace")
    return {
        "eligibility_status": str(status),
        "eligibility_source": str(source),
        "research_question_eligible": "Yes" if eligible else "No",
        "eligibility_note": note,
        "retrieval_provenance": provenance,
    }


def answerability_statuses(state: ReportState) -> tuple[str, str]:
    """Return recorded execution and result statuses without legacy inference."""
    execution = state.question_answerability_assessment_status
    result = (state.question_answerability_assessment.status
              if state.question_answerability_assessment is not None else "not_assessed")
    return execution, result


def independent_answerability_lines(state: ReportState) -> list[str]:
    """Render the Phase 2 assessment and source-local coverage from stored fields."""
    execution, result_status = answerability_statuses(state)
    assessment = state.question_answerability_assessment
    lines = [
        "This independent check requires one eligible source to cover every required question facet "
        "and have qualifying NLI support linked to that same source. Coverage from separate sources is not combined.",
        f"- Assessment execution status: {_text(execution)}",
        f"- Independent answerability status: {_text(result_status)}",
        f"- Legacy Draft-Derived Assessment: {_text(state.question_answerability)}",
    ]
    if assessment is None:
        if state.question_answerability_assessment_failure:
            lines.append(f"- Assessment failure: {_text(state.question_answerability_assessment_failure)}")
        elif execution == "not_run":
            lines.append("- Independent assessment is unavailable; no Phase 2 result was recorded.")
        else:
            lines.append("- No independent assessment result was recorded.")
        return lines

    lines.append(f"- Original question in validated specification: {_text(assessment.question_spec.original_question)}")
    if assessment.supporting_source is not None:
        lines.append(f"- Supporting source: {_text(assessment.supporting_source.source_key)}")
    if assessment.supporting_claim_ids:
        lines.append("- Supporting claim IDs: " + ", ".join(map(_text, assessment.supporting_claim_ids)))
    if assessment.required_facets_covered:
        lines.append("- Overall required facets covered: " + ", ".join(map(_text, assessment.required_facets_covered)))
    if assessment.required_facets_missing:
        lines.append("- Overall required facets missing: " + ", ".join(map(_text, assessment.required_facets_missing)))
    if assessment.reason:
        lines.append(f"- Assessment rationale: {_text(assessment.reason)}")

    lines.append("")
    lines.append("### Per-source facet coverage")
    if not assessment.source_coverage:
        lines.append("- No per-source coverage was recorded.")
    for coverage in assessment.source_coverage:
        identity = coverage.source_identity
        identity_details = (
            f"identity level {identity.identity_level} · documents {identity.document_ids} · "
            f"evidence {identity.evidence_ids} · chunks {identity.chunk_ids}"
        )
        if identity.study_id_verified and identity.study_id:
            identity_details += f" · verified study {identity.study_id}"
        lines.extend([
            f"- **Source:** {_text(identity.source_key)} ({_text(identity_details)})",
            f"  - Eligibility status: {_text(coverage.eligibility_status)}",
            "  - Required facets covered: " + (", ".join(map(_text, coverage.required_facets_covered)) or "None"),
            "  - Required facets unresolved/not covered: " + (", ".join(map(_text, coverage.required_facets_unresolved)) or "None"),
        ])
        if coverage.claim_verdicts:
            for claim_id, verdict in coverage.claim_verdicts.items():
                evidence_ids = coverage.claim_evidence_ids.get(claim_id, [])
                lines.append(
                    f"  - Linked claim { _text(claim_id)}: verdict {_text(verdict or 'unavailable')} · "
                    f"evidence IDs {', '.join(map(_text, evidence_ids)) or 'None'}"
                )
        else:
            lines.append("  - Linked claim IDs: None · linked evidence IDs: None")
        if coverage.reason:
            lines.append(f"  - Source rationale/unresolved reason: {_text(coverage.reason)}")

    if assessment.conflicts:
        lines.extend(["", "### Unresolved conflicts"])
        for conflict in assessment.conflicts:
            sources = ", ".join(_text(identity.source_key) for identity in conflict.source_identities)
            detail = f"{conflict.kind} · sources: {sources}"
            if conflict.claim_id:
                detail += f" · claim: {_text(conflict.claim_id)}"
            if conflict.facet:
                detail += f" · facet: {_text(conflict.facet)}"
            lines.append(f"- {detail} · {_text(conflict.description)}")
    return lines


def _snippet(evidence: Evidence) -> str:
    text = " ".join(evidence.text.split())
    return _text(text if len(text) <= 200 else text[:199] + "…") or "Unavailable"


def evidence_link(chunk_id: int, prefix: str = "report-evidence") -> str:
    return f"[Chunk {chunk_id}](#{prefix}-{chunk_id})"


def evidence_catalog(state: ReportState, prefix: str = "report-evidence") -> str:
    chunks = {item.chunk_id: item for result in state.results for item in result.evidence}
    chunks.update({item.chunk_id: item for item in state.evidence_chunks})
    sections = []
    for chunk_id, item in sorted(chunks.items()):
        positions = (f"{item.sent_start} (start only)" if item.sent_end is None
                     else f"{item.sent_start}–{item.sent_end}")
        queries = state.retrieval_queries.get(chunk_id, [])
        provenance = "; ".join(map(_text, queries)) if queries else "Unavailable for question retrieval."
        url = pubmed_url(state.source_pmids.get(item.doc_id))
        sections.append(
            f'<a id="{prefix}-{chunk_id}"></a>\n\n'
            f"#### Chunk {chunk_id}\n\n"
            f"**{_text(item.title)}** · doc_id: {item.doc_id} · sentence indices (zero-based): {positions}\n\n"
            f"**Research retrieval queries:** {provenance}\n\n"
            + (f"[PubMed record]({url})\n\n" if url else "")
            + f"> {_text(item.text)}"
        )
    return "\n\n".join(sections)


def verification_profile_fields(profile: VerificationProfile) -> dict[str, str | int | float]:
    return {
        "Reranker": profile.reranker or "Disabled",
        "NLI model": profile.nli_model,
        "Retrieval pool size": profile.pool_size,
        "Support threshold": profile.support_threshold,
        "Refute threshold": profile.refute_threshold,
    }


def draft_review_warning(state: ReportState) -> str | None:
    reasons = []
    verdicts = {claim.displayed_result for claim in state.results}
    if "REFUTED" in verdicts:
        reasons.append("refuted claims")
    if "NEI" in verdicts:
        reasons.append("claims with insufficient evidence")
    if any(check.status in CITATION_ISSUES for check in state.citation_checks):
        reasons.append("citation issues")
    if state.node_status.get("citation") in {"failed", "partial"}:
        reasons.append("a failed citation check")
    if any(claim.status != "completed" for claim in state.results):
        reasons.append("incomplete claim verification")
    if any(claim.unresolved_evidence for claim in state.results):
        reasons.append("opposing passage votes with unresolved scope")
    return f"Review this draft before relying on it. The run recorded {', '.join(reasons)}." if reasons else None


def _heldout_limitation() -> str:
    try:
        path = REPO_ROOT / "results" / "e2e_final_heldout.json"
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        n = data["evaluated_claims"]
        accuracy = data["accuracy"]
        low, high = data["accuracy_wilson_95_ci"]
        if type(n) is not int or n <= 0 or not (0 <= accuracy <= 1 and 0 <= low <= high <= 1):
            raise ValueError("Invalid held-out metrics.")
        correct = round(accuracy * n)
        if abs(accuracy - correct / n) > 1e-9:
            raise ValueError("Accuracy does not match a whole claim count.")
    except (OSError, ValueError, TypeError, KeyError):
        return "- Final held-out retrieval-to-verdict claim verification accuracy is unavailable."
    return (
        f"- Final held-out retrieval-to-verdict claim verification accuracy was {accuracy:.1%} "
        f"({correct}/{n}, Wilson 95% CI {low:.1%}–{high:.1%}). The interval is wide."
    )


def render_report(state: ReportState) -> str:
    """Render recorded results without running models or fetching metadata."""
    lines = [
        "# Fact Verification Report", "",
        f"**Question:** {_text(state.question)}", "",
        f"**Date (UTC):** {datetime.now(timezone.utc).date().isoformat()}",
    ]

    def section(title: str, body: list[str]) -> None:
        lines.extend(["", f"## {title}", "", *(body or ["None"])])

    section("Sub-questions", [f"- {_text(question)}" for question in state.sub_questions])
    counts = state.verification_counts
    draft_status = state.draft.status if state.draft else "unavailable"
    if draft_status == "ok":
        draft_status = "generation ok"
    issues = sum(check.status in CITATION_ISSUES for check in state.citation_checks)
    section("Executive summary", [
        *[f"- {label}: {count}" for label, count in counts.items()],
        f"- Workflow status: {state.workflow_status}",
        f"- Draft status: {draft_status}",
        f"- Conflicts: {len(state.conflicts)}",
        f"- Citation issues: {issues}",
        f"- Errors: {len(state.errors)}",
        "",
        f"The pipeline evaluated {counts['Evaluated claims']} claim(s). "
        f"It displayed {counts['SUPPORTED']} supported, {counts['REFUTED']} refuted, and {counts['NEI']} NEI.",
        f"It flagged {len(state.conflicts)} potential conflict(s) and {issues} citation issue(s).",
        *[f"- **Claim-level NLI support with compatible research-question eligibility:** {_text(result.claim_text)} — "
          f"{evidence_link(result.decisive_evidence.chunk_id)}"
          for result in state.results if result.status == "completed" and result.verdict == "SUPPORTED"
          and not result.unresolved_evidence and result.decisive_evidence is not None
          and any(link.claim_id == result.claim_id
                  and result.decisive_evidence.evidence_id in link.evidence_ids
                  and claim_evidence_display(link)["research_question_eligible"] == "Yes"
                  for trace in state.claim_traces for link in trace.nli_evidence_links)],
    ])
    section("Research methodology", [
        "Research mode decomposes the question and searches the local SciFact corpus. "
        "The planner, drafter, and extractor use the configured LLM. Claims are independently "
        "retrieved and evaluated by pretrained DeBERTa. Citation checks test each draft sentence "
        "against its own cited passage. External lookups resolve bibliographic identity only.",
    ])

    if state.draft and state.draft.status == "failed":
        draft = [f"Draft generation failed: {_text(state.draft.error_type or 'Unknown error')}"]
    elif state.draft and state.draft.status == "ok" and state.draft.answer:
        warning = draft_review_warning(state)
        draft = ["**Draft status: generation ok**", "",
                 "This draft requires review. The verdict sections record the verification findings.", ""]
        if warning:
            draft.extend([f"**{warning}**", ""])
        draft.extend(
            f"- Sentence {item.sentence_id} · {_text(item.text)}"
            for item in state.draft.sentences
        )
        if not state.draft.sentences:
            draft.extend(_text(line) for line in state.draft.answer.splitlines())
    elif state.draft and state.draft.status == "insufficient_evidence":
        reason = state.draft.reason or "The supplied evidence did not answer the question."
        draft = [f"Insufficient evidence: {_text(reason)}"]
    else:
        draft = ["No draft answer was generated."]
    section("Draft answer", draft)
    section("Independent Research Question Answerability (Phase 2)", independent_answerability_lines(state))

    for verdict, heading in (
        ("SUPPORTED", "Claim-level NLI support (SUPPORTED)"),
        ("REFUTED", "Refuted claims (REFUTED)"),
        ("NEI", "Not enough info (NEI)"),
        ("Unverified", "Unverified claims"),
        ("Provisional", "Provisional claims"),
        ("Unresolved conflict", "Unresolved conflicting claims"),
    ):
        claims = []
        for result in state.results:
            if result.displayed_result != verdict:
                continue
            claims.append(f"- **Claim:** {_text(result.claim_text)}")
            if result.unresolved_evidence:
                claims.append(f"  - Review required. Opposing passage votes have unresolved scope. Raw NLI verdict: {result.verdict or 'unverified'}.")
            elif result.displayed_result == "Provisional":
                claims.append(f"  - Raw NLI verdict: {result.verdict}.")
            if result.reason:
                claims.append(f"  - {_text(result.reason)}")
            if result.verdict is not None:
                claims.append(f"  - Max pair score: {_score(result.confidence)}")
            top = result.evidence[0] if result.evidence else None
            for label, evidence in (
                ("Top retrieved evidence", top), ("Decisive NLI evidence", result.decisive_evidence),
            ):
                if evidence is None:
                    detail = "None (NEI is a threshold outcome)" if label.startswith("Decisive") and verdict == "NEI" else "None"
                    claims.append(f"  - {label}: {detail}")
                    continue
                claims.append(f"  - {label}: {_snippet(evidence)}")
                claims.append(
                    f"  - Title: {_text(evidence.title)} · doc_id: {evidence.doc_id} · "
                    f"chunk_id: {evidence.chunk_id} · sent_start: {evidence.sent_start}"
                )
                claims.append(f"  - Inspect {evidence_link(evidence.chunk_id)}")
        section(heading, claims)

    mapping = []
    links_by_claim_evidence = {
        (link.claim_id, evidence_id): link
        for trace in state.claim_traces for link in trace.nli_evidence_links
        for evidence_id in link.evidence_ids
    }
    for result in state.results:
        origin = result.origin
        mapping.append(f"### {_text(result.claim_id)} · {_text(result.claim_text)}")
        mapping.append("")
        mapping.append(f"- Displayed result: {result.displayed_result}")
        mapping.append(f"- Raw NLI verdict: {result.verdict or 'Unavailable'} ({result.status})")
        if result.unresolved_evidence:
            mapping.append("- Review required because passages cast opposing votes.")
        sentence_ids = origin.draft_sentence_ids if origin else []
        source_ids = origin.chunk_ids if origin else []
        if origin is None or origin.incomplete:
            mapping.append("- Extraction lineage is missing or incomplete.")
        if sentence_ids:
            mapping.append("- Draft sentences: " + ", ".join(map(str, sentence_ids)))
        if source_ids:
            mapping.append("- Extraction sources reported by the extractor: " + ", ".join(map(evidence_link, source_ids)))
        for check in state.citation_checks:
            if check.sentence_number in sentence_ids:
                reference = evidence_link(check.chunk_id) if check.chunk_id is not None else _text(check.reference or "No reference")
                mapping.append(f"- Draft citation, sentence {check.sentence_number}: {reference} · "
                               f"{CITATION_LABELS.get(check.status, check.status)}")
        for item in result.evidence:
            scores = result.nli_scores.get(item.evidence_id, {})
            scores_text = ", ".join(f"{label} {_score(scores.get(label))}"
                                    for label in ("entailment", "contradiction", "neutral"))
            link = links_by_claim_evidence.get((result.claim_id, item.evidence_id))
            display = claim_evidence_display(link)
            nli_verdict = link.verdict if link is not None else result.verdict
            if link is not None and link.nli_scores:
                scores_text = ", ".join(
                    f"{label} {_score(link.nli_scores.get(label))}"
                    for label in ("entailment", "contradiction", "neutral")
                )
            mapping.append(
                f"- Claim-level NLI verdict: {nli_verdict or 'Unavailable'} · "
                f"evidence_id: {_text(item.evidence_id)} · doc_id: {item.doc_id} · "
                f"chunk_id: {item.chunk_id} · {evidence_link(item.chunk_id)} · scores: {scores_text}"
            )
            mapping.append(f"  - Retrieval provenance: {display['retrieval_provenance']}")
            mapping.append(f"  - Eligibility status: {display['eligibility_status']}")
            mapping.append(f"  - Eligible for a research-question finding: {display['research_question_eligible']}")
            mapping.append(f"  - {display['eligibility_note']}")
        mapping.append("")
    section("Claim-to-evidence mapping", mapping)

    evidence_by_claim = {
        (result.claim_id, evidence.evidence_id): evidence
        for result in state.results
        for evidence in result.evidence
    }
    conflicts = []
    for conflict in state.conflicts:
        claim_ids = (conflict.claim_id_a, conflict.claim_id_b)
        conflicts.append(f"- **{_text(claim_ids[0])} / {_text(claim_ids[1])}**")
        conflicts.append(f"  - {_text(conflict.kind.replace('_', ' '))} · Scope: {conflict.scope}")
        conflicts.append(f"  - {_text(conflict.explanation)}")
        for index, (side, claim_id) in enumerate(zip(("A", "B"), claim_ids, strict=True)):
            evidence_id = conflict.evidence_ids[index] if index < len(conflict.evidence_ids) else None
            evidence = evidence_by_claim.get((claim_id, evidence_id))
            detail = (
                f"doc_id: {evidence.doc_id} · {_snippet(evidence)} · {evidence_link(evidence.chunk_id)}"
                if evidence else f"Evidence unavailable ({_text(evidence_id)})"
            )
            conflicts.append(f"  - {side}: {detail}")
        for name in ("topic_similarity", "a_to_b", "b_to_a"):
            conflicts.append(f"  - {name}: {_score(conflict.scores.get(name))}")
        conflicts.append(f"  - min_direction_score: {_score(conflict.min_direction_score)}")
    coverage = []
    if analysis := state.conflict_analysis:
        coverage = [f"Scored {analysis.scored}/{analysis.eligible} eligible pairs "
                    f"({analysis.same_claim_scored} same claim, {analysis.cross_claim_scored} cross claim). "
                    f"Budget skips: {analysis.budget_skipped}. Claims beyond limit: {analysis.claims_skipped}. Failed: {analysis.failed}. "
                    f"Cross-claim unavailable: {analysis.cross_unavailable}."]
    section("Potential conflicts", ["*automated, needs human review*", "", *coverage, *(conflicts or ["None"])])

    citations = []
    if state.citation_checks:
        citations.extend([
            "| Reference | Status | Entailment score | Title match |",
            "| --- | --- | --- | --- |",
        ])
        for check in state.citation_checks:
            status = _text(check.status)
            if check.status in CITATION_ISSUES:
                status = f"**{status}**"
            citations.append(
                f"| {_text(check.reference)} | {status} | {_score(check.entailment_score)} "
                f"| {_score(check.title_match_score)} |"
            )
    section("Citation checks", citations)
    section("Draft citation trace", [
        f"- Sentence {check.sentence_number or '?'} · "
        + (evidence_link(check.chunk_id) if check.chunk_id is not None else _text(check.reference or "No reference"))
        + f" · {_text(CITATION_LABELS.get(check.status, check.status))}"
        + (f" · {_text(check.detail)}" if check.detail else "")
        for check in state.citation_checks
    ])

    section("Off-topic claims", [
        f"- {_text(claim)} · relevance score: {_score(state.relevance_scores.get(claim))}"
        for claim in state.off_topic_claims
    ])
    section("Rejected claims", [
        f"- {_text(claim.get('preview', 'Unavailable'))} · reason: "
        f"{_text(claim.get('reason', 'Unavailable'))}"
        for claim in state.rejected_claims
    ])

    trace_lines = [
        f"- Legacy Draft-Derived Assessment: {_text(state.question_answerability)}",
        f"- Citation status: {_text(state.citation_status)}"
        + (f" · skip reason: {_text(state.citation_skip_reason)}" if state.citation_skip_reason else ""),
    ]
    for trace in state.claim_traces:
        trace_lines.append(
            f"- **{_text(trace.claim_id)}** · extraction position {trace.original_position} · "
            f"{_text(trace.selection_status)} · relevance: {_score(trace.relevance_score)} · "
            f"evaluation: {_text(trace.evaluation_status)} · NLI verdict: {_text(trace.verdict or 'None')} · "
            f"final verdict: {_text(trace.final_verdict or 'None')}"
        )
        trace_lines.append(f"  - Claim: {_text(trace.claim_text)}")
        if trace.exclusion_reason:
            trace_lines.append(f"  - Exclusion reason: {_text(trace.exclusion_reason)}")
        for evidence in trace.evidence:
            scores = trace.nli_scores.get(evidence.evidence_id, {})
            score_text = ", ".join(f"{_text(label)}={_score(value)}" for label, value in scores.items()) or "Unavailable"
            span = f"{evidence.sent_start}–{evidence.sent_end}" if evidence.sent_end is not None else f"{evidence.sent_start} (start only)"
            trace_lines.append(
                f"  - Evidence {_text(evidence.evidence_id)} · doc_id {evidence.doc_id} · "
                f"chunk {evidence.chunk_id} · sentence span {span} · "
                f"retrieval {_score(evidence.retrieval_score)} · rerank {_score(evidence.rerank_score)} · "
                f"NLI: {score_text}"
            )
            link = next((item for item in trace.nli_evidence_links
                         if evidence.evidence_id in item.evidence_ids), None)
            display = claim_evidence_display(link)
            trace_lines.extend([
                f"    - Claim-level NLI verdict: {(link.verdict if link else trace.verdict) or 'Unavailable'}",
                f"    - Retrieval provenance: {display['retrieval_provenance']}",
                f"    - Eligibility status: {display['eligibility_status']} · "
                f"eligible for a research-question finding: {display['research_question_eligible']}",
                f"    - {display['eligibility_note']}",
            ])
        traced_ids = {evidence.evidence_id for evidence in trace.evidence}
        for link in trace.nli_evidence_links:
            for index, evidence_id in enumerate(link.evidence_ids):
                if evidence_id in traced_ids:
                    continue
                display = claim_evidence_display(link)
                document_id = link.document_ids[index] if index < len(link.document_ids) else "Unavailable"
                chunk_id = link.chunk_ids[index] if index < len(link.chunk_ids) else "Unavailable"
                score_text = ", ".join(
                    f"{_text(label)}={_score(value)}" for label, value in link.nli_scores.items()
                ) or "Unavailable"
                trace_lines.extend([
                    f"  - Evidence {_text(evidence_id)} · doc_id {document_id} · chunk {chunk_id} · "
                    f"NLI: {score_text}",
                    f"    - Claim-level NLI verdict: {link.verdict or 'Unavailable'}",
                    f"    - Retrieval provenance: {display['retrieval_provenance']}",
                    f"    - Eligibility status: {display['eligibility_status']} · "
                    f"eligible for a research-question finding: {display['research_question_eligible']}",
                    f"    - {display['eligibility_note']}",
                ])
    section("Research claim trace", trace_lines)

    run_info = []
    nodes = state.node_status.keys() | state.timings.keys()
    if nodes:
        run_info.extend(["| Node | Status | Time (s) |", "| --- | --- | --- |"])
        for node in dict.fromkeys([*state.node_status, *state.timings]):
            status = state.node_status.get(node, "Unavailable")
            run_info.append(f"| {_text(node)} | {status} | {_score(state.timings.get(node))} |")
    else:
        run_info.append("None")
    run_info.extend(["", f"- Planner source: {_text(state.planner_source)}"])
    if state.planner_fallback_reason:
        run_info.append(f"- Planner fallback reason: {_text(state.planner_fallback_reason)}")
    run_info.extend(["", "### Errors", ""])
    run_info.extend([
        f"- {_text(error.node)} ({_text(error.error_type)}): {_text(error.message)}"
        for error in state.errors
    ] or ["None"])
    section("Pipeline run info", run_info)
    if state.inference_counts:
        section("Inference counters", [f"- {_text(name)}: {count}"
                                       for name, count in sorted(state.inference_counts.items())])
    if state.verification_profile:
        section("Effective verification profile", [
            f"- {label}: {_text(value)}"
            for label, value in verification_profile_fields(state.verification_profile).items()
        ])
    section("Limitations", [_heldout_limitation(), *LIMITATIONS.splitlines()])

    references = {(item.doc_id, item.title) for item in state.evidence_chunks}
    references.update((item.doc_id, item.title) for item in evidence_by_claim.values())
    entries = []
    for doc_id, title in sorted(references):
        url = pubmed_url(state.source_pmids.get(doc_id))
        entries.append(f"- doc_id: {doc_id} · {_text(title)}" + (f" · [PubMed record]({url})" if url else ""))
    note = ("External links identify publications. Citation entailment is listed separately."
            if state.source_pmids else "URLs are unavailable for SciFact documents.")
    section("References", [*(entries or ["None"]), "",
                           "These documents were retrieved from SciFact. See the citation checks for draft support.", note])
    catalog = evidence_catalog(state)
    if catalog:
        section("Evidence passages", [catalog])
    return "\n".join(lines) + "\n"
