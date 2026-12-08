"""Turn the router's search choices into search options (2026-12-08, owner's decision).

The router may name one document (its section choice was removed, owner 2026-12-08). A named
document narrows the search only when the question itself carries a word that marks that
document: a word of its file name or title that no other document's file name or title has.
A wrong pick by the router can then never hide the right document. A broad question (several
documents) searches each document on its own (spread).
"""

import re
from pathlib import PurePosixPath
from typing import Any

from app.rag.routing.classifier import document_for
from app.schema.models import DocumentSummary, RouteDecision

WORD = re.compile(r"[a-z0-9]+")
# Words this short, or this common in titles, never mark a document on their own.
MIN_MARK_LENGTH = 4
COMMON_WORDS = frozenset(
    {"with", "from", "that", "this", "what", "which", "paper", "document", "using", "their",
     "into", "about", "over", "through", "learning", "language", "model", "models"}
)


def search_options(
    decision: RouteDecision, documents: list[DocumentSummary], question: str
) -> dict[str, Any]:
    """Return the SearchIn fields the decision sets: multihop, spread, named document."""
    named = named_document(decision, documents, question)
    return {
        "multihop": decision.multihop,
        "spread": decision.spread,
        "document_id": None if named is None or decision.spread else named,
    }


def named_document(
    decision: RouteDecision, documents: list[DocumentSummary], question: str
) -> str | None:
    """Return the router's document ID when the question carries one of its marking words."""
    document = document_for(decision, documents)
    if document is None:
        return None
    others = [other for other in documents if other.document_id != document.document_id]
    marks = marking_words(document, others)
    return document.document_id if marks & set(words(question)) else None


def marking_words(document: DocumentSummary, others: list[DocumentSummary]) -> set[str]:
    """Return the words of the document's file name and title that no other document has."""
    taken = set().union(*(set(_name_words(other)) for other in others)) if others else set()
    return {
        word for word in _name_words(document)
        if len(word) >= MIN_MARK_LENGTH and word not in COMMON_WORDS and word not in taken
    }


def _name_words(document: DocumentSummary) -> list[str]:
    """Return the words of the document's file stem and title."""
    stem = PurePosixPath(document.filename).stem
    return words(f"{stem} {document.title}")


def words(text: str) -> list[str]:
    """Return the lowercase words of the text (underscores and dashes split words)."""
    return WORD.findall(text.lower().replace("_", " "))
