"""Resolve draft citations against SciFact or optional Crossref metadata."""

import logging
import re
from collections.abc import Mapping, Sequence
from urllib.parse import quote

import requests

from src.config import Settings, load_settings
from src.retrieval.search import load_chunk_metadata
from src.schemas import CitationCheck, DraftSentence, Evidence
from src.verification.nli import score_pair

LOGGER = logging.getLogger(__name__)
REFERENCE = re.compile(r"\[([^\[\]\n]*)\]")
DOI = re.compile(r"(?:doi:\s*|https?://doi\.org/)?(10\.\d{4,9}/\S+)", re.IGNORECASE)
CROSSREF_WORKS = "https://api.crossref.org/works"


def _crossref_metadata(doi: str) -> tuple[bool | None, str | None]:
    try:
        response = requests.get(f"{CROSSREF_WORKS}/{quote(doi, safe='')}", timeout=5, allow_redirects=False)
        if response.status_code == 404:
            return False, None
        if response.status_code != 200:
            LOGGER.warning("Crossref lookup returned HTTP %s.", response.status_code)
            return None, None
        record = response.json()["message"]
        if not isinstance(record, dict):
            raise ValueError("Unexpected Crossref work record.")
        titles = record.get("title")
        title = next((item for item in titles if isinstance(item, str) and item.strip()), None) if isinstance(titles, list) else None
        return True, title
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        LOGGER.warning("Crossref lookup failed (%s). DOI existence is unknown.", type(error).__name__)
        return None, None


def _title_score(expected: str | None, actual: str | None) -> float | None:
    if not expected or not actual:
        return None
    if expected.strip().casefold() == actual.strip().casefold():
        return 1.0
    try:
        from rapidfuzz import fuzz, utils
    except ModuleNotFoundError as error:
        if error.name != "rapidfuzz":
            raise
        LOGGER.warning("Cannot compare citation titles because rapidfuzz is not installed.")
        return None
    return float(fuzz.ratio(expected, actual, processor=utils.default_process)) / 100


def validate_draft(
    draft_sentences: Sequence[str | DraftSentence] | str,
    chunks: Sequence[Evidence | dict[str, object]],
    *,
    settings: Settings | None = None,
    check_dois: bool = False,
    reference_titles: Mapping[str, str] | None = None,
) -> list[CitationCheck]:
    """Validate each bracketed reference in one-sentence-per-line draft text.

    Compare optional titles by reference label without brackets. A DOI lookup
    checks metadata only because the work's text is unavailable for NLI.
    """
    settings = settings or load_settings()
    sentences = draft_sentences.splitlines() if isinstance(draft_sentences, str) else draft_sentences
    supplied = {
        item.chunk_id: item for item in map(Evidence.model_validate, chunks)
    }
    canon = None
    doi_cache: dict[str, tuple[bool | None, str | None]] = {}
    checks = []
    for number, sentence in enumerate(sentences, 1):
        rejected = set()
        if isinstance(sentence, DraftSentence):
            number, text = sentence.sentence_id, sentence.text
            references = list(map(str, sentence.chunk_ids + sentence.rejected_chunk_ids))
            rejected = set(map(str, sentence.rejected_chunk_ids))
        else:
            text = REFERENCE.sub("", sentence).strip()
            references = [match.strip() for match in REFERENCE.findall(sentence)]
        if not references:
            if text:
                checks.append(CitationCheck(
                    reference="", exists=None, title_match_score=None, supports_claim=None,
                    status="missing_reference", sentence_number=number,
                    detail="The sentence has no evidence reference.",
                ))
            continue
        for reference in dict.fromkeys(references):
            exists = False
            supports = None
            title_score = None
            entailment = None
            status = "unresolvable"
            detail = "Reference is not a supplied chunk ID."
            linked_chunk = None
            expected_title = (reference_titles or {}).get(reference)
            if re.fullmatch(r"[0-9]{1,20}", reference):
                chunk_id = int(reference)
                item = supplied.get(chunk_id) if reference not in rejected else None
                if item is not None:
                    try:
                        if canon is None:
                            canon = load_chunk_metadata(settings.chunks_path)
                        chunk = canon[chunk_id] if chunk_id < len(canon) else None
                        if chunk is None or any(
                            chunk.get(field) != getattr(item, field)
                            for field in ("chunk_id", "doc_id", "sent_start", "title")
                        ):
                            detail = "Supplied passage does not match the canonical SciFact record."
                            checks.append(CitationCheck(
                                reference=reference, exists=False, title_match_score=None, supports_claim=None,
                                status=status, sentence_number=number, detail=detail,
                            ))
                            continue
                        exists = True
                        linked_chunk = chunk_id
                        title_score = _title_score(expected_title or item.title, chunk["title"])
                        entailment = score_pair(
                            text, chunk["text"], settings=settings, evidence_id=f"chunk_{chunk_id}"
                        ).probabilities["entailment"]
                    except Exception:
                        status = "unverified"
                        detail = "Canonical evidence or NLI scoring could not be processed."
                    else:
                        supports = entailment >= settings.citation_entailment_threshold
                        status = "supported" if supports else "citation_mismatch"
                        detail = None if supports else "The cited passage did not meet the entailment cutoff."
            elif check_dois and (doi := DOI.fullmatch(reference)):
                exists = None
                status = "unchecked"
                if check_dois:
                    identifier = doi.group(1).casefold()
                    if identifier not in doi_cache:
                        doi_cache[identifier] = _crossref_metadata(identifier)
                    exists, title = doi_cache[identifier]
                    title_score = _title_score(expected_title, title)
                    status = "metadata_only" if exists else "unresolvable"
            checks.append(CitationCheck(
                reference=reference,
                exists=exists,
                title_match_score=title_score,
                supports_claim=supports,
                status=status,
                sentence_number=number,
                entailment_score=entailment,
                chunk_id=linked_chunk,
                detail=detail,
            ))
    return checks
