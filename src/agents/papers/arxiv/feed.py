"""Parses the arXiv API's Atom feed into ArxivPaper records.

The feed is untrusted XML, so it is parsed with defusedxml (no entities, no external
references). An entry that doesn't parse is skipped and counted, never guessed at.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring
from pydantic import ValidationError

from agents.papers.arxiv.models import ArxivPaper

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
ERROR_ID_PREFIX = "http://arxiv.org/api/errors"
# The entry ID is the abstract URL with the version: .../abs/2411.01234v2
ENTRY_ID = re.compile(r"/abs/(?P<arxiv_id>.+)v(?P<version>\d+)$")


class ArxivError(Exception):
    """The arXiv API refused a request, failed, or sent something unusable."""


@dataclass(frozen=True)
class FeedPage:
    """One page of results: the parsed papers, the raw entry count, and the query's total."""

    papers: list[ArxivPaper]
    entries: int
    skipped: int
    total_results: int


def parse_feed(xml: bytes) -> FeedPage:
    """Parse one API response page, or raise ArxivError for bad XML or an API error entry."""
    root = _parse_xml(xml)
    entries = root.findall(f"{ATOM}entry")
    _raise_on_api_error(entries)
    papers = [paper for entry in entries if (paper := _paper(entry)) is not None]
    return FeedPage(
        papers=papers,
        entries=len(entries),
        skipped=len(entries) - len(papers),
        total_results=_total_results(root),
    )


def _parse_xml(xml: bytes) -> Element:
    """Parse the bytes safely, or raise ArxivError."""
    try:
        return fromstring(xml)
    except (ParseError, DefusedXmlException) as exc:
        raise ArxivError(f"arXiv sent a feed that is not valid XML ({type(exc).__name__})") from exc


def _raise_on_api_error(entries: list[Element]) -> None:
    """ArXiv reports a bad query as a single entry whose ID is an error URL."""
    for entry in entries:
        if _text(entry, f"{ATOM}id").startswith(ERROR_ID_PREFIX):
            raise ArxivError(f"arXiv API error: {_text(entry, f'{ATOM}summary') or 'unknown'}")


def _paper(entry: Element) -> ArxivPaper | None:
    """Return the entry as a paper, or None when it is missing or has bad fields."""
    match = ENTRY_ID.search(_text(entry, f"{ATOM}id"))
    category = entry.find(f"{ARXIV}primary_category")
    if match is None or category is None:
        return None
    try:
        return ArxivPaper(
            arxiv_id=match["arxiv_id"],
            version=int(match["version"]),
            title=" ".join(_text(entry, f"{ATOM}title").split()),
            published=_timestamp(entry, f"{ATOM}published"),
            updated=_timestamp(entry, f"{ATOM}updated"),
            primary_category=category.get("term", ""),
        )
    except (ValidationError, ValueError):
        return None


def _timestamp(entry: Element, tag: str) -> datetime:
    """Return an entry's ISO timestamp (arXiv writes 2024-11-05T18:00:00Z)."""
    return datetime.fromisoformat(_text(entry, tag))


def _total_results(root: Element) -> int:
    """Return the query's total result count, or 0 when the feed omits it."""
    value = _text(root, f"{OPENSEARCH}totalResults")
    return int(value) if value.isdigit() else 0


def _text(element: Element, tag: str) -> str:
    """Return a child's stripped text, or an empty string."""
    child = element.find(tag)
    return (child.text or "").strip() if child is not None else ""
