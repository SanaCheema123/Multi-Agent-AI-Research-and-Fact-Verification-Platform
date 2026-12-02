"""Resolve links for local SciFact sources using publication metadata."""

import re
from functools import lru_cache
from html import unescape

import requests

SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", unescape(re.sub(r"<[^>]*>", " ", text)).casefold()))


class _Unresolved(Exception):
    pass


@lru_cache(maxsize=128)
def _verified_pmid(title: str, passage: str) -> str:
    """Cache confirmed identities only. Unavailable records can be retried later."""
    terms = _words(title)
    words = _words(passage).split()
    if not terms or len(words) < 16:
        raise _Unresolved

    response = requests.get(
        SEARCH, params={"query": f'TITLE:"{terms}" AND SRC:MED',
                        "resultType": "core", "format": "json", "pageSize": 6},
        timeout=(2, 3), allow_redirects=False,
    )
    if response.status_code != 200:
        raise _Unresolved
    data = response.json()
    records = data["resultList"]["result"]
    if data["hitCount"] > len(records):
        raise _Unresolved
    matches = set()
    phrases = {" ".join(words[start:start + 16]) for start in range(len(words) - 15)}
    for record in records:
        if not isinstance(record, dict) or record.get("source") != "MED":
            continue
        if _words(str(record.get("title", ""))) != terms:
            continue
        abstract = f" {_words(str(record.get('abstractText', '')))} "
        pmid = record.get("pmid")
        if (isinstance(pmid, str) and re.fullmatch(r"[1-9][0-9]{0,9}", pmid)
                and any(f" {phrase} " in abstract for phrase in phrases)):
            matches.add(pmid)
    if len(matches) != 1:
        raise _Unresolved
    return matches.pop()


def resolve_pmid(title: str, passage: str) -> str | None:
    try:
        return _verified_pmid(title, passage)
    except (_Unresolved, requests.RequestException, ValueError, KeyError, TypeError):
        return None


def pubmed_url(pmid: str | None) -> str | None:
    if pmid and re.fullmatch(r"[1-9][0-9]{0,9}", pmid):
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    return None
