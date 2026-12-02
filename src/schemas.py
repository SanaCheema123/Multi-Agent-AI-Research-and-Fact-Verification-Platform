"""Shared records for evidence, verification, and workflow state."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Verdict = Literal["SUPPORTED", "REFUTED", "NEI"]
NodeStatus = Literal["pending", "running", "done", "partial", "failed", "skipped"]
FacetName = Literal["population", "intervention", "comparator", "outcome", "study_design"]
FacetRequirement = Literal["required", "optional", "unknown"]
FacetMatchStatus = Literal["match", "mismatch", "missing", "unknown", "not_assessed"]
EvidenceEligibilityStatus = Literal[
    "compatible", "incompatible", "incomplete", "unknown", "not_assessed"
]
VERDICT_SCORE_LABEL = {"SUPPORTED": "entailment", "REFUTED": "contradiction", "NEI": "neutral"}


class QuestionFacet(BaseModel):
    """One requested question facet, retaining wording and normalized value."""

    requirement: FacetRequirement = "unknown"
    original_wording: str | None = None
    normalized_value: str | None = None
    qualifiers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def normalized_value_has_source_wording(self) -> "QuestionFacet":
        if self.normalized_value is not None and self.original_wording is None:
            raise ValueError("A normalized facet value must retain its original wording.")
        if self.original_wording is not None and not self.original_wording.strip():
            raise ValueError("Facet original wording must not be blank.")
        if self.normalized_value is not None and not self.normalized_value.strip():
            raise ValueError("A normalized facet value must not be blank.")
        return self


class ResearchQuestionSpec(BaseModel):
    """Typed, provenance-preserving interpretation of a research question."""

    original_question: str = Field(min_length=1)
    population: QuestionFacet = Field(default_factory=QuestionFacet)
    intervention: QuestionFacet = Field(default_factory=QuestionFacet)
    comparator: QuestionFacet = Field(default_factory=QuestionFacet)
    outcome: QuestionFacet = Field(default_factory=QuestionFacet)
    study_design: QuestionFacet = Field(default_factory=QuestionFacet)

    @model_validator(mode="after")
    def original_question_is_not_blank(self) -> "ResearchQuestionSpec":
        if not self.original_question.strip():
            raise ValueError("The original research question must not be blank.")
        return self


class FacetAssessment(BaseModel):
    """Assessment of one requested facet against one evidence source."""

    facet: FacetName
    requested: QuestionFacet
    status: FacetMatchStatus = "not_assessed"
    observed_original_wording: str | None = None
    observed_normalized_value: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def normalized_observation_has_source_wording(self) -> "FacetAssessment":
        if self.observed_normalized_value is not None and self.observed_original_wording is None:
            raise ValueError("A normalized observation must retain its original wording.")
        if (self.observed_original_wording is not None
                and not self.observed_original_wording.strip()):
            raise ValueError("Observed original wording must not be blank.")
        if (self.observed_normalized_value is not None
                and not self.observed_normalized_value.strip()):
            raise ValueError("Observed normalized value must not be blank.")
        return self


class EvidenceFacetObservation(BaseModel):
    """One extracted facet with its verbatim source span when available."""

    original_wording: str | None = None
    normalized_value: str | None = None
    presence: Literal["present", "absent", "ambiguous", "unreported"] = "present"
    supporting_quote: str | None = None
    supporting_span_start: int | None = Field(default=None, ge=0)
    supporting_span_end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def span_is_coherent(self) -> "EvidenceFacetObservation":
        if self.normalized_value is not None and self.original_wording is None:
            raise ValueError("A normalized observation must retain original wording.")
        if self.presence in {"absent", "ambiguous", "unreported"} and self.normalized_value is not None:
            raise ValueError("Unresolved facets cannot have normalized values.")
        if (self.supporting_quote is None) != (self.supporting_span_start is None):
            raise ValueError("A supporting quote and start offset must be supplied together.")
        if (self.supporting_quote is None) != (self.supporting_span_end is None):
            raise ValueError("A supporting quote and end offset must be supplied together.")
        if self.supporting_quote is not None and self.supporting_span_end != (
            self.supporting_span_start + len(self.supporting_quote)
        ):
            raise ValueError("Supporting span offsets must cover the exact quote.")
        if self.presence == "present" and self.supporting_quote is not None:
            if not self.original_wording or self.original_wording not in self.supporting_quote:
                raise ValueError("Original wording must occur in its supporting quote.")
        return self


class EvidenceSourceIdentity(BaseModel):
    """Passage/document/publication identity with explicitly verified study linkage."""

    source_key: str = Field(min_length=1)
    identity_level: Literal["passage", "document", "publication", "study"] = "passage"
    study_id: str | None = None
    study_id_verified: bool = False
    publication_id: str | None = None
    document_ids: list[int] = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    chunk_ids: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def identity_is_unambiguous(self) -> "EvidenceSourceIdentity":
        if not self.source_key.strip():
            raise ValueError("Source key must not be blank.")
        if self.study_id is not None and not self.study_id.strip():
            raise ValueError("Study ID must not be blank when supplied.")
        if self.publication_id is not None and not self.publication_id.strip():
            raise ValueError("Publication ID must not be blank when supplied.")
        if self.study_id_verified and not self.study_id:
            raise ValueError("A verified study identity requires study_id.")
        if self.identity_level == "study" and not self.study_id_verified:
            raise ValueError("Study-level identity requires a verified study_id.")
        if self.identity_level == "publication" and not self.publication_id:
            raise ValueError("Publication-level identity requires publication_id.")
        if self.identity_level == "document" and len(set(self.document_ids)) != 1:
            raise ValueError("Document-level identity must contain exactly one document ID.")
        if len(set(self.document_ids)) != 1 and not self.study_id_verified:
            raise ValueError("Multiple documents require a verified shared study_id.")
        for name, values in (("document_ids", self.document_ids),
                             ("evidence_ids", self.evidence_ids),
                             ("chunk_ids", self.chunk_ids)):
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must not contain duplicates.")
        if any(item < 0 for item in self.document_ids) or any(item < 0 for item in self.chunk_ids):
            raise ValueError("Document and chunk IDs must be non-negative.")
        if any(not item.strip() for item in self.evidence_ids):
            raise ValueError("Evidence IDs must not be blank.")
        return self

    def same_verified_study(self, other: "EvidenceSourceIdentity") -> bool:
        """Return true only for an explicitly verified shared study identifier."""
        return bool(
            self.study_id_verified and other.study_id_verified
            and self.study_id is not None and self.study_id == other.study_id
        )


class EvidenceEligibilityAssessment(BaseModel):
    """Evidence/question compatibility assessed within one source identity."""

    status: EvidenceEligibilityStatus = "not_assessed"
    question_spec: ResearchQuestionSpec
    source_identity: EvidenceSourceIdentity
    facet_assessments: list[FacetAssessment] = Field(default_factory=list)
    reason: str | None = None

    @model_validator(mode="after")
    def eligibility_matches_facet_assessments(self) -> "EvidenceEligibilityAssessment":
        names = [assessment.facet for assessment in self.facet_assessments]
        if len(names) != len(set(names)):
            raise ValueError("Each question facet may be assessed only once per source.")
        if self.status == "not_assessed" and self.facet_assessments:
            raise ValueError("not_assessed eligibility cannot contain facet decisions.")

        requested = {
            "population": self.question_spec.population,
            "intervention": self.question_spec.intervention,
            "comparator": self.question_spec.comparator,
            "outcome": self.question_spec.outcome,
            "study_design": self.question_spec.study_design,
        }
        assessments = {item.facet: item.status for item in self.facet_assessments}
        required = {name for name, facet in requested.items() if facet.requirement == "required"}
        required_states = [assessments.get(name) for name in required]

        if self.status == "compatible":
            if not required or any(status != "match" for status in required_states):
                raise ValueError("Compatible evidence must match every required facet in this source.")
        elif self.status == "incompatible":
            if "mismatch" not in required_states:
                raise ValueError("Incompatible evidence requires a mismatch on a required facet.")
        elif self.status == "incomplete":
            if "missing" not in required_states or "mismatch" in required_states:
                raise ValueError("Incomplete evidence requires a missing, non-mismatched required facet.")
        elif self.status == "unknown":
            if (not self.facet_assessments
                    or not any(assessments.get(name) in {"unknown", "not_assessed"} for name in required)
                    or any(assessments.get(name) in {"mismatch", "missing"} for name in required)):
                raise ValueError("Unknown eligibility requires an unresolved required facet.")
        return self


class QuestionAnswerabilityAssessment(BaseModel):
    """Question-level conclusion with a single-source evidence basis."""

    status: Literal[
        "answerable", "conflicting_evidence", "insufficient_evidence", "incomplete", "unknown", "not_assessed"
    ] = "not_assessed"
    question_spec: ResearchQuestionSpec
    evidence_assessments: list[EvidenceEligibilityAssessment] = Field(default_factory=list)
    supporting_source: EvidenceSourceIdentity | None = None
    supporting_claim_ids: list[str] = Field(default_factory=list)
    required_facets_covered: list[FacetName] = Field(default_factory=list)
    required_facets_missing: list[FacetName] = Field(default_factory=list)
    source_coverage: list["SourceFacetCoverage"] = Field(default_factory=list)
    conflicts: list["AnswerabilityConflict"] = Field(default_factory=list)
    reason: str | None = None

    @model_validator(mode="after")
    def answerability_has_coherent_source_and_facets(self) -> "QuestionAnswerabilityAssessment":
        if len(self.required_facets_covered) != len(set(self.required_facets_covered)):
            raise ValueError("Covered facets must not contain duplicates.")
        if len(self.required_facets_missing) != len(set(self.required_facets_missing)):
            raise ValueError("Missing facets must not contain duplicates.")
        if set(self.required_facets_covered) & set(self.required_facets_missing):
            raise ValueError("A facet cannot be both covered and missing.")
        required = {
            name for name in ("population", "intervention", "comparator", "outcome", "study_design")
            if getattr(self.question_spec, name).requirement == "required"
        }
        if not set(self.required_facets_covered + self.required_facets_missing).issubset(required):
            raise ValueError("Answerability coverage lists may contain only required question facets.")
        if any(item.question_spec != self.question_spec for item in self.evidence_assessments):
            raise ValueError("Evidence assessments must use the same question specification.")
        coverage_sources = [item.source_identity for item in self.source_coverage]
        if any(source in coverage_sources[:index] for index, source in enumerate(coverage_sources)):
            raise ValueError("Source coverage entries must have unique source identities.")
        if any(source not in [item.source_identity for item in self.evidence_assessments]
               for source in coverage_sources):
            raise ValueError("Source coverage must reference an evidence assessment.")
        if self.status == "conflicting_evidence" and not self.conflicts:
            raise ValueError("Conflicting evidence status requires an explicit conflict record.")
        if self.conflicts and self.status != "conflicting_evidence":
            raise ValueError("Explicit conflicts cannot be hidden under a non-conflict status.")
        if self.status == "answerable":
            compatible_sources = [
                assessment.source_identity
                for assessment in self.evidence_assessments
                if assessment.status == "compatible"
            ]
            if not self.supporting_claim_ids:
                raise ValueError("Answerable status requires at least one supporting claim ID.")
            multi_source_support = any(
                item.eligibility_status == "compatible"
                and set(item.supporting_claim_ids) & set(self.supporting_claim_ids)
                for item in self.source_coverage
            )
            if not multi_source_support and (
                self.supporting_source is None or self.supporting_source not in compatible_sources
            ):
                raise ValueError("Answerable status requires a compatible supporting source identity and linked support.")
            single_source_complete = any(
                item.eligibility_status == "compatible"
                and required.issubset(set(item.required_facets_covered))
                and set(item.supporting_claim_ids) & set(self.supporting_claim_ids)
                for item in self.source_coverage
            )
            if not required or (not required.issubset(set(self.required_facets_covered))
                                and not single_source_complete):
                raise ValueError("Answerable status requires one source covering every required facet.")
            if self.required_facets_missing:
                raise ValueError("Answerable status cannot list missing required facets.")
        return self


class SourceFacetCoverage(BaseModel):
    """Required-facet coverage retained independently for one source identity."""

    source_identity: EvidenceSourceIdentity
    eligibility_status: EvidenceEligibilityStatus
    required_facets_covered: list[FacetName] = Field(default_factory=list)
    required_facets_unresolved: list[FacetName] = Field(default_factory=list)
    supporting_claim_ids: list[str] = Field(default_factory=list)
    claim_verdicts: dict[str, Verdict | None] = Field(default_factory=dict)
    claim_evidence_ids: dict[str, list[str]] = Field(default_factory=dict)
    reason: str | None = None

    @model_validator(mode="after")
    def coverage_is_coherent(self) -> "SourceFacetCoverage":
        if set(self.required_facets_covered) & set(self.required_facets_unresolved):
            raise ValueError("A source facet cannot be both covered and unresolved.")
        if not set(self.supporting_claim_ids).issubset(self.claim_verdicts):
            raise ValueError("Supporting claim IDs require source-linked verdicts.")
        if not set(self.claim_evidence_ids).issubset(self.claim_verdicts):
            raise ValueError("Linked evidence IDs require source-linked claims.")
        return self


class AnswerabilityConflict(BaseModel):
    """Explicit conflict between evidence sources; never an NLI rewrite."""

    kind: Literal["opposing_nli_verdicts", "conflicting_facet_values"]
    source_identities: list[EvidenceSourceIdentity] = Field(min_length=2)
    claim_id: str | None = None
    facet: FacetName | None = None
    description: str

    @model_validator(mode="after")
    def conflict_has_distinct_sources(self) -> "AnswerabilityConflict":
        if len(self.source_identities) < 2 or any(
            source in self.source_identities[:index]
            for index, source in enumerate(self.source_identities)
        ):
            raise ValueError("A conflict requires at least two distinct source identities.")
        if self.kind == "opposing_nli_verdicts" and not self.claim_id:
            raise ValueError("Opposing NLI conflict requires a claim ID.")
        if self.kind == "conflicting_facet_values" and not self.facet:
            raise ValueError("Facet conflict requires a facet name.")
        return self


class EvidenceExtractionDiagnostic(BaseModel):
    """Bounded, input-free validation detail for one evidence passage."""

    evidence_id: str = Field(min_length=1)
    chunk_id: int | None = Field(default=None, ge=0)
    location: list[str | int] = Field(default_factory=list)
    error_type: str = Field(min_length=1, max_length=256)
    message: str = Field(min_length=1, max_length=256)
    attempt: int = Field(ge=1)


class EvidenceSourceTrace(BaseModel):
    """Serializable source-level extraction and eligibility audit record."""

    source_identity: EvidenceSourceIdentity | None = None
    document_id: int | None = None
    evidence_id: str | None = None
    chunk_id: int | None = None
    identity_failure: str | None = None
    passage_text: str | None = None
    question_assessment_status: Literal[
        "spec_unavailable", "awaiting_eligibility", "eligibility_assessed",
        "eligibility_failed", "extraction_unavailable",
    ] = "awaiting_eligibility"
    extraction_status: Literal["pending", "completed", "failed", "not_attempted"] = "pending"
    extraction_failure: str | None = None
    extraction_diagnostics: list[EvidenceExtractionDiagnostic] = Field(default_factory=list)
    extraction_diagnostics_truncated: int = Field(default=0, ge=0)
    observations: dict[FacetName, EvidenceFacetObservation] = Field(default_factory=dict)
    facet_assessments: list[FacetAssessment] = Field(default_factory=list)
    eligibility_status: EvidenceEligibilityStatus = "not_assessed"
    eligibility_reasons: list[str] = Field(default_factory=list)
    eligibility_failure: str | None = None
    passed_to_drafting: bool = False
    draft_decision: Literal[
        "not_evaluated", "included_compatible", "included_legacy_unassessed",
        "excluded_incompatible", "excluded_unresolved",
    ] = "not_evaluated"
    draft_decision_reason: str | None = None

    @model_validator(mode="after")
    def trace_status_is_coherent(self) -> "EvidenceSourceTrace":
        if self.source_identity is None and (
            self.extraction_status != "failed" or not self.identity_failure
        ):
            raise ValueError("Missing source identity requires a failed extraction and identity failure reason.")
        if self.source_identity is None and self.eligibility_status != "not_assessed":
            raise ValueError("Evidence without a valid source identity cannot be assessed for eligibility.")
        if self.extraction_status == "failed" and not self.extraction_failure:
            raise ValueError("Failed extraction requires a failure reason.")
        if self.extraction_status != "completed" and self.observations:
            raise ValueError("Unsuccessful extraction cannot contain facet observations.")
        if self.extraction_status != "completed" and self.eligibility_status != "not_assessed":
            raise ValueError("Eligibility cannot be assessed when extraction did not complete.")
        if self.eligibility_failure is not None and self.eligibility_status != "not_assessed":
            raise ValueError("Failed eligibility assessment must remain not_assessed.")
        if self.eligibility_status != "not_assessed" and not self.eligibility_reasons:
            raise ValueError("Assessed eligibility requires an explainable reason.")
        if self.passage_text is not None and not self.passage_text.strip():
            raise ValueError("Stored passage text must not be blank.")
        for name, observation in self.observations.items():
            if observation.supporting_quote is None:
                continue
            if self.passage_text is None or self.passage_text[
                observation.supporting_span_start:observation.supporting_span_end
            ] != observation.supporting_quote:
                raise ValueError(f"{name} quote offsets must match the stored passage text.")
        if self.passed_to_drafting and (
            self.extraction_status != "completed" or self.eligibility_status != "compatible"
        ) and self.draft_decision != "included_legacy_unassessed":
            raise ValueError("Only compatible or explicitly legacy-unassessed evidence may reach drafting.")
        if self.draft_decision in {"included_compatible", "included_legacy_unassessed"}:
            if not self.passed_to_drafting:
                raise ValueError("Included evidence must be marked as passed to drafting.")
        elif self.passed_to_drafting:
            raise ValueError("Excluded or unevaluated evidence cannot be passed to drafting.")
        if self.draft_decision == "included_compatible" and self.eligibility_status != "compatible":
            raise ValueError("Compatible inclusion requires compatible eligibility.")
        if self.draft_decision == "included_legacy_unassessed" and self.eligibility_status != "not_assessed":
            raise ValueError("Legacy inclusion requires eligibility to remain not_assessed.")
        if self.draft_decision == "excluded_incompatible" and self.eligibility_status != "incompatible":
            raise ValueError("Incompatible exclusion requires incompatible eligibility.")
        if self.draft_decision == "excluded_unresolved" and self.eligibility_status not in {
            "incomplete", "unknown", "not_assessed",
        }:
            raise ValueError("Unresolved exclusion requires an unresolved eligibility status.")
        if self.draft_decision != "not_evaluated" and not self.draft_decision_reason:
            raise ValueError("A draft decision requires an explainable reason.")
        names = [item.facet for item in self.facet_assessments]
        if len(names) != len(set(names)):
            raise ValueError("Source trace facet assessments must be unique.")
        return self


class ClaimEvidenceLink(BaseModel):
    """Claim-level verdict linked to the exact evidence passages actually scored by NLI."""

    claim_id: str
    # A malformed or incomplete upstream identifier must not be replaced by a
    # fabricated identity. The raw identifiers below remain available instead.
    source_identity: EvidenceSourceIdentity | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    document_ids: list[int] = Field(default_factory=list)
    chunk_ids: list[int] = Field(default_factory=list)
    evidence_text: str | None = None
    verdict: Verdict | None
    nli_scores: dict[str, float] = Field(default_factory=dict)
    eligibility_status: EvidenceEligibilityStatus = "not_assessed"
    eligibility_source: Literal["research_source_trace", "not_assessed"] = "not_assessed"
    verification_status: Literal["scored", "not_scored", "failed"] = "not_scored"
    failure: str | None = None
    verdict_scope: Literal["claim_aggregate"] = "claim_aggregate"

    @model_validator(mode="after")
    def evidence_belongs_to_source(self) -> "ClaimEvidenceLink":
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("NLI evidence IDs must be unique within a claim link.")
        if self.source_identity is not None and not set(self.evidence_ids).issubset(self.source_identity.evidence_ids):
            raise ValueError("NLI evidence IDs must belong to the linked source identity.")
        if self.source_identity is None and self.eligibility_status != "not_assessed":
            raise ValueError("Evidence without a verified source identity cannot inherit eligibility.")
        if self.eligibility_source == "not_assessed" and self.eligibility_status != "not_assessed":
            raise ValueError("Eligibility status requires an explicit research source trace.")
        return self


QuestionAnswerabilityAssessment.model_rebuild()


class Evidence(BaseModel):
    evidence_id: str
    chunk_id: int = Field(ge=0)
    doc_id: int
    title: str
    sent_start: int = Field(ge=0)
    text: str
    retrieval_score: float
    rerank_score: float | None = None
    sent_end: int | None = None


class ClaimResult(BaseModel):
    claim_id: str
    claim_text: str
    sub_question: str | None = None
    evidence: list[Evidence]
    verdict: Verdict | None
    nli_scores: dict[str, dict[str, float]]
    confidence: float = Field(ge=0, le=1)
    nli_model_name: str
    status: Literal["completed", "partial", "failed"] = "completed"
    reason: str | None = None
    processing_errors: list[str] = Field(default_factory=list)
    origin: "ClaimOrigin | None" = None
    unresolved_evidence: bool = False

    @property
    def displayed_result(self) -> str:
        if self.unresolved_evidence:
            return "Unresolved conflict"
        if self.verdict is None or self.status == "failed":
            return "Unverified"
        if self.status == "partial":
            return "Provisional"
        return self.verdict

    @property
    def decisive_evidence(self) -> Evidence | None:
        """Find the chunk with the highest score for a positive verdict."""
        if self.verdict in (None, "NEI"):
            return None
        label = VERDICT_SCORE_LABEL[self.verdict]
        scored = [item for item in self.evidence if label in self.nli_scores.get(item.evidence_id, {})]
        return max(scored, key=lambda item: self.nli_scores[item.evidence_id][label], default=None)


class Conflict(BaseModel):
    claim_id_a: str
    claim_id_b: str
    evidence_ids: list[str]
    explanation: str
    scores: dict[str, float]
    kind: Literal["same_claim", "cross_claim"] = "cross_claim"
    scope: Literal["unknown", "comparable", "non_comparable"] = "unknown"

    @property
    def min_direction_score(self) -> float | None:
        forward = self.scores.get("a_to_b")
        reverse = self.scores.get("b_to_a")
        return min(forward, reverse) if forward is not None and reverse is not None else None


class ConflictAnalysis(BaseModel):
    eligible: int = 0
    scored: int = 0
    budget_skipped: int = 0
    failed: int = 0
    scope_unknown: int = 0
    same_claim_scored: int = 0
    cross_claim_scored: int = 0
    cross_unavailable: bool = False
    claims_skipped: int = 0


class CitationCheck(BaseModel):
    reference: str
    exists: bool | None
    title_match_score: float | None
    supports_claim: bool | None
    status: str
    sentence_number: int | None = None
    entailment_score: float | None = Field(default=None, ge=0, le=1)
    chunk_id: int | None = None
    detail: str | None = None


class DraftSentence(BaseModel):
    sentence_id: int
    text: str
    chunk_ids: list[int]
    rejected_chunk_ids: list[int] = Field(default_factory=list)


class ClaimOrigin(BaseModel):
    draft_sentence_ids: list[int] = Field(default_factory=list)
    chunk_ids: list[int] = Field(default_factory=list)
    incomplete: bool = False


class DraftState(BaseModel):
    answer: str | None = None
    status: Literal["ok", "insufficient_evidence", "failed"]
    reason: str | None = None
    error_type: str | None = None
    sentences: list[DraftSentence] = Field(default_factory=list)


class ClaimTrace(BaseModel):
    """Run-local claim lineage from extraction through verification."""

    claim_id: str
    original_position: int = Field(ge=1)
    claim_text: str
    relevance_score: float | None = None
    selection_status: Literal["pending", "selected", "excluded"] = "pending"
    exclusion_reason: str | None = None
    evaluation_status: Literal["not_selected", "pending", "completed", "partial", "failed"] = "not_selected"
    verification_status: Literal["not_evaluated", "pending", "completed", "partial", "failed", "no_evidence"] = "not_evaluated"
    verification_reason: str | None = None
    verification_failures: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    nli_scores: dict[str, dict[str, float]] = Field(default_factory=dict)
    verdict: Verdict | None = None
    final_verdict: Literal[
        "SUPPORTED", "REFUTED", "NEI", "Unverified", "Provisional", "Unresolved conflict"
    ] | None = None
    question_facet_assessments: list[FacetAssessment] = Field(default_factory=list)
    evidence_eligibility_assessments: list[EvidenceEligibilityAssessment] = Field(default_factory=list)
    nli_evidence_links: list[ClaimEvidenceLink] = Field(default_factory=list)

    @model_validator(mode="after")
    def nli_links_match_trace(self) -> "ClaimTrace":
        available = {item.evidence_id for item in self.evidence}
        for link in self.nli_evidence_links:
            if link.claim_id != self.claim_id:
                raise ValueError("NLI evidence link claim ID must match its ClaimTrace.")
            if not set(link.evidence_ids).issubset(available):
                raise ValueError("NLI evidence links must reference evidence stored on the claim trace.")
            linked_evidence = [item for item in self.evidence if item.evidence_id in link.evidence_ids]
            if link.source_identity is not None and any(
                item.doc_id not in link.source_identity.document_ids
                or item.chunk_id not in link.source_identity.chunk_ids
                for item in linked_evidence
            ):
                raise ValueError("NLI source identity must match linked evidence document and chunk IDs.")
        return self


class NodeError(BaseModel):
    node: str
    error_type: str
    message: str


class VerificationProfile(BaseModel):
    reranker: str | None
    nli_model: str
    pool_size: int
    support_threshold: float
    refute_threshold: float


class ReportState(BaseModel):
    question: str
    mode: Literal["research", "claim"] = "research"
    planner_source: Literal["not_run", "llm", "deterministic_fallback", "failed"] = "not_run"
    planner_fallback_reason: str | None = None
    research_question_spec: ResearchQuestionSpec | None = None
    research_question_spec_status: Literal["not_run", "available", "unavailable"] = "not_run"
    verification_profile: VerificationProfile | None = None
    sub_questions: list[str] = Field(default_factory=list)
    evidence_chunks: list[Evidence] = Field(default_factory=list)
    # Exact source passages with an explicit compatible eligibility decision.
    # This is intentionally narrower than drafting input and independent NLI retrieval.
    claim_extraction_evidence_chunks: list[Evidence] = Field(default_factory=list)
    retrieval_queries: dict[int, list[str]] = Field(default_factory=dict)
    claim_origins: dict[str, ClaimOrigin] = Field(default_factory=dict)
    source_pmids: dict[int, str] = Field(default_factory=dict)
    draft: DraftState | None = None
    claims: list[str] = Field(default_factory=list)
    claim_extraction_status: Literal[
        "not_run", "completed", "skipped_no_eligible_evidence",
        "skipped_no_eligible_draft_sentences",
    ] = "not_run"
    claim_traces: list[ClaimTrace] = Field(default_factory=list)
    rejected_claims: list[dict[str, int | str]] = Field(default_factory=list)
    off_topic_claims: list[str] = Field(default_factory=list)
    relevance_scores: dict[str, float] = Field(default_factory=dict)
    results: list[ClaimResult] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    conflict_analysis: ConflictAnalysis | None = None
    inference_counts: dict[str, int] = Field(default_factory=dict)
    citation_checks: list[CitationCheck] = Field(default_factory=list)
    citation_status: Literal["not_run", "completed", "skipped", "failed"] = "not_run"
    citation_skip_reason: str | None = None
    question_answerability: Literal[
        "not_assessed", "answer_provided", "insufficient_evidence", "draft_failed"
    ] = "not_assessed"
    question_answerability_assessment: QuestionAnswerabilityAssessment | None = None
    question_answerability_assessment_status: Literal[
        "not_run", "completed", "not_assessed", "failed"
    ] = "not_run"
    question_answerability_assessment_failure: str | None = None
    evidence_source_traces: list[EvidenceSourceTrace] = Field(default_factory=list)
    evidence_extraction_status: Literal[
        "not_run", "not_applicable", "completed", "partial", "failed", "no_usable_evidence",
    ] = "not_run"
    evidence_extraction_mode: Literal[
        "not_run", "not_applicable", "legacy_no_spec", "phase2_spec", "phase2_unavailable",
    ] = "not_run"
    report_markdown: str | None = None
    errors: list[NodeError] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    node_status: dict[str, NodeStatus] = Field(default_factory=dict)

    @property
    def verification_counts(self) -> dict[str, int]:
        counts = dict.fromkeys(("SUPPORTED", "REFUTED", "NEI", "Unverified",
                               "Provisional", "Unresolved conflict"), 0)
        for result in self.results:
            counts[result.displayed_result] += 1
        return {
            "Extracted claims": len(self.claims) + len(self.off_topic_claims) if self.mode == "research" else 0,
            "Evaluated claims": sum(result.verdict is not None or bool(result.nli_scores) for result in self.results),
            **counts,
        }

    @property
    def workflow_status(self) -> str:
        if self.errors:
            verified = any(result.status == "completed" or result.nli_scores for result in self.results)
            if self.mode == "claim":
                return "partial" if verified else "failed"
            usable = self.evidence_chunks or verified or (self.draft and self.draft.answer)
            return "partial" if usable else "failed"
        if "partial" in self.node_status.values():
            return "partial"
        if not self.node_status or all(status == "skipped" for status in self.node_status.values()):
            return "skipped"
        return "completed"
