"""Deterministic, conservative eligibility assessment for one evidence source."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas import (
    EvidenceEligibilityAssessment, EvidenceFacetObservation, EvidenceSourceIdentity, FacetAssessment,
    FacetName, QuestionFacet, ResearchQuestionSpec,
)

FACETS: tuple[FacetName, ...] = (
    "population", "intervention", "comparator", "outcome", "study_design",
)


class EvidenceCandidate(BaseModel):
    """A single-study candidate and explicitly extracted facet observations."""

    model_config = ConfigDict(extra="forbid")
    source_identity: EvidenceSourceIdentity | None = None
    document_id: int = Field(ge=0)
    evidence_id: str = Field(min_length=1)
    chunk_id: int | None = Field(default=None, ge=0)
    observations: dict[FacetName, EvidenceFacetObservation] = Field(default_factory=dict)
    passage_text: str | None = None

    @model_validator(mode="after")
    def evidence_identity_and_spans_match(self) -> "EvidenceCandidate":
        identity = self.source_identity
        if identity is not None:
            if self.document_id not in identity.document_ids:
                raise ValueError("Candidate document ID must belong to source identity.")
            if self.evidence_id not in identity.evidence_ids:
                raise ValueError("Candidate evidence ID must belong to source identity.")
            if self.chunk_id is not None and self.chunk_id not in identity.chunk_ids:
                raise ValueError("Candidate chunk ID must belong to source identity.")
        for name, observation in self.observations.items():
            if observation.supporting_quote is None:
                continue
            start, end = observation.supporting_span_start, observation.supporting_span_end
            if self.passage_text is None or self.passage_text[start:end] != observation.supporting_quote:
                raise ValueError(f"{name} quote offsets must identify an exact span in passage_text.")
        return self


def _norm(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _same(requested: QuestionFacet, observed: EvidenceFacetObservation) -> bool:
    target = _norm(requested.normalized_value or requested.original_wording or "")
    values = [v for v in (observed.normalized_value, observed.original_wording) if v]
    return bool(target and any(target == _norm(v) for v in values))


def _facet(spec_facet: QuestionFacet, name: FacetName,
           observation: EvidenceFacetObservation | None) -> FacetAssessment:
    if spec_facet.requirement == "unknown":
        return FacetAssessment(facet=name, requested=spec_facet, status="not_assessed")
    if spec_facet.requirement == "optional":
        return FacetAssessment(facet=name, requested=spec_facet, status="not_assessed")
    if observation is None or observation.presence in {"unreported", "ambiguous"}:
        status = "unknown"
        reason = "Facet information is unavailable or ambiguous."
        original = normalized = None
    elif observation.presence == "absent":
        status, reason = "missing", "The source explicitly reports this facet as absent."
        original = normalized = None
    else:
        original, normalized = observation.original_wording, observation.normalized_value
        if not original:
            return FacetAssessment(facet=name, requested=spec_facet, status="unknown",
                                   reason="No source wording was supplied.")
        if _same(spec_facet, observation):
            status, reason = "match", "Source wording matches the requested facet."
        elif observation.normalized_value and spec_facet.normalized_value:
            status, reason = "mismatch", "Explicit normalized facet values differ."
        else:
            status, reason = "unknown", "A lexical difference alone does not establish mismatch."
    return FacetAssessment(
        facet=name, requested=spec_facet, status=status,
        observed_original_wording=original, observed_normalized_value=normalized,
        reason=reason,
    )


def assess_evidence_eligibility(
    question_spec: ResearchQuestionSpec, candidate: EvidenceCandidate,
) -> EvidenceEligibilityAssessment:
    """Assess required facets independently within exactly one candidate identity.

    This function does not score claim support or alter any NLI verdict. Missing
    identity is represented by a unique per-candidate source key and is never
    used to combine evidence with another candidate.
    """
    identity = candidate.source_identity or EvidenceSourceIdentity(
        source_key=f"unidentified-document:{candidate.document_id}:{candidate.evidence_id}",
        document_ids=[candidate.document_id], evidence_ids=[candidate.evidence_id],
        chunk_ids=[candidate.chunk_id] if candidate.chunk_id is not None else [],
    )
    facets = [_facet(getattr(question_spec, name), name, candidate.observations.get(name))
              for name in FACETS]
    required = [item for item in facets if item.requested.requirement == "required"]
    states = {item.status for item in required}
    if not required:
        status = "not_assessed"
        facets = []
    elif "mismatch" in states:
        status = "incompatible"
    elif "missing" in states:
        status = "incomplete"
    elif "unknown" in states or "not_assessed" in states:
        status = "unknown"
    elif states == {"match"}:
        status = "compatible"
    else:
        status = "unknown"
    return EvidenceEligibilityAssessment(
        status=status, question_spec=question_spec, source_identity=identity,
        facet_assessments=facets,
        reason="Eligibility is assessed independently of claim-level NLI.",
    )
