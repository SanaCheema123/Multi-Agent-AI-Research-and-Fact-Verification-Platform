"""Independent, single-source question answerability assessment."""

from src.evidence_eligibility import FACETS
from src.schemas import (
    AnswerabilityConflict, ClaimEvidenceLink, EvidenceEligibilityAssessment,
    EvidenceSourceIdentity, QuestionAnswerabilityAssessment, ResearchQuestionSpec,
    SourceFacetCoverage,
)

SupportingClaimVerdict = ClaimEvidenceLink


def assess_question_answerability(
    original_question: str,
    question_spec: ResearchQuestionSpec,
    evidence_assessments: list[EvidenceEligibilityAssessment],
    supporting_claims: list[SupportingClaimVerdict],
) -> QuestionAnswerabilityAssessment:
    """Assess complete facet coverage and claim support within one source.

    NLI labels are inputs to this question-level decision only. They are never
    modified. A source must itself be compatible and have a SUPPORTED linked
    claim before the result can be ``answerable``.
    """
    if not original_question.strip():
        raise ValueError("Original research question must not be blank.")
    if question_spec.original_question != original_question:
        raise ValueError("ResearchQuestionSpec must preserve the exact original question.")
    if any(item.question_spec != question_spec for item in evidence_assessments):
        raise ValueError("Every evidence assessment must use the supplied question specification.")
    claim_source_pairs = [(claim.claim_id, claim.source_identity) for claim in supporting_claims]
    if len(claim_source_pairs) != len(set((claim_id, identity.source_key, tuple(identity.evidence_ids))
                                          for claim_id, identity in claim_source_pairs)):
        raise ValueError("Claim IDs must be unique within an exact source evidence set.")
    for claim in supporting_claims:
        matched = [item.source_identity for item in evidence_assessments
                   if item.source_identity == claim.source_identity]
        if not matched:
            raise ValueError("Each supporting claim must reference an assessed source identity.")
        if not set(claim.evidence_ids).issubset(claim.source_identity.evidence_ids):
            raise ValueError("Claim evidence IDs must match the linked source identity.")

    required = [name for name in FACETS if getattr(question_spec, name).requirement == "required"]
    if not required:
        return QuestionAnswerabilityAssessment(
            status="not_assessed", question_spec=question_spec,
            evidence_assessments=evidence_assessments,
            reason="The question specification has no required facets.",
        )
    if not evidence_assessments:
        return QuestionAnswerabilityAssessment(
            status="insufficient_evidence", question_spec=question_spec,
            evidence_assessments=[], required_facets_missing=required,
            reason="No evidence assessments were supplied.",
        )

    source_coverage = []
    for item in evidence_assessments:
        states = {facet.facet: facet.status for facet in item.facet_assessments}
        covered = [name for name in required if states.get(name) == "match"]
        unresolved = [name for name in required if name not in covered]
        links = [claim for claim in supporting_claims
                 if claim.source_identity == item.source_identity]
        coverage_reason = (
            "Only compatible, source-local coverage can establish answerability."
            if item.status == "compatible" and len(covered) == len(required)
            else f"Source eligibility is {item.status}; unresolved required facets: "
                 f"{', '.join(unresolved) if unresolved else 'none'}."
        )
        if item.reason:
            coverage_reason = f"{coverage_reason} {item.reason}"
        source_coverage.append(SourceFacetCoverage(
            source_identity=item.source_identity,
            eligibility_status=item.status,
            required_facets_covered=covered,
            required_facets_unresolved=unresolved,
            supporting_claim_ids=[claim.claim_id for claim in links if claim.verdict == "SUPPORTED"],
            claim_verdicts={claim.claim_id: claim.verdict for claim in links},
            claim_evidence_ids={claim.claim_id: list(claim.evidence_ids) for claim in links},
            reason=coverage_reason,
        ))

    compatible = [item for item in source_coverage if item.eligibility_status == "compatible"]
    # Only an identical claim ID with opposing verdicts across compatible sources
    # is treated as an explicit NLI conflict. Verdicts themselves remain untouched.
    conflicts = []
    claims_by_id: dict[str, list[ClaimEvidenceLink]] = {}
    for claim in supporting_claims:
        if any(item.source_identity == claim.source_identity
               and item.eligibility_status == "compatible" for item in source_coverage):
            claims_by_id.setdefault(claim.claim_id, []).append(claim)
    for claim_id, links in claims_by_id.items():
        supported_sources = [link.source_identity for link in links if link.verdict == "SUPPORTED"]
        refuted_sources = [link.source_identity for link in links if link.verdict == "REFUTED"]
        if supported_sources and refuted_sources:
            distinct_sources = []
            for identity in [*supported_sources, *refuted_sources]:
                if identity not in distinct_sources:
                    distinct_sources.append(identity)
            if len(distinct_sources) > 1:
                conflicts.append(AnswerabilityConflict(
                    kind="opposing_nli_verdicts", source_identities=distinct_sources,
                    claim_id=claim_id,
                    description="Compatible sources produced opposing NLI verdicts for the same claim.",
                ))

    supported_links = [claim for claim in supporting_claims
                       if claim.verdict == "SUPPORTED"
                       and any(item.source_identity == claim.source_identity
                               and item.eligibility_status == "compatible" for item in source_coverage)]
    complete_sources = [item for item in compatible
                        if len(item.required_facets_covered) == len(required)]
    supported_source_identities = [claim.source_identity for claim in supported_links]
    complete_supported_sources = [
        item for item in complete_sources
        if item.source_identity in supported_source_identities
    ]
    if conflicts:
        status = "conflicting_evidence"
        reason = "Compatible evidence sources contain opposing NLI verdicts; review is required."
    elif complete_supported_sources:
        status = "answerable"
        reason = "At least one compatible source independently covers every required facet and has linked support."
    elif complete_sources:
        status = "unknown"
        reason = ("Compatible evidence covers required facets, but no single complete source has linked "
                  "SUPPORTED NLI evidence.")
    elif any(item.status == "incomplete" for item in evidence_assessments):
        status = "incomplete"
        reason = "At least one source explicitly lacks a required facet; source coverage remains separate."
    elif any(item.status in {"unknown", "not_assessed"} for item in evidence_assessments):
        status = "unknown"
        reason = "Required facet information remains unknown or unassessed within available sources."
    else:
        status = "insufficient_evidence"
        reason = "No compatible source independently covers every required facet."

    all_covered = source_coverage[0].required_facets_covered if len(source_coverage) == 1 else []
    all_missing = source_coverage[0].required_facets_unresolved if len(source_coverage) == 1 else []
    supporting_sources = []
    for claim in supported_links:
        if claim.source_identity not in supporting_sources:
            supporting_sources.append(claim.source_identity)
    supporting_source = supporting_sources[0] if len(supporting_sources) == 1 else None
    supported_ids = list(dict.fromkeys(claim.claim_id for claim in supported_links))

    return QuestionAnswerabilityAssessment(
        status=status, question_spec=question_spec,
        evidence_assessments=evidence_assessments,
        supporting_source=supporting_source, supporting_claim_ids=supported_ids,
        required_facets_covered=all_covered, required_facets_missing=all_missing,
        source_coverage=source_coverage, conflicts=conflicts, reason=reason,
    )
