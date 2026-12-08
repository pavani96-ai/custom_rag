"""Tests for the router's search options: named document, spread, and reference lists."""

from app.rag.routing.search_scope import marking_words, named_document, search_options
from app.schema.models import DocumentSummary, RouteDecision

DOCUMENTS = [
    DocumentSummary(document_id="crag", filename="crag_corrective_rag_2024.pdf",
                    title="Corrective Retrieval Augmented Generation"),
    DocumentSummary(document_id="raptor", filename="raptor_2024.pdf",
                    title="RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"),
    DocumentSummary(document_id="novel", filename="red_house_mystery.txt",
                    title="The Red House Mystery"),
]


def test_marking_words_leave_out_words_other_documents_share() -> None:
    """"2024" and "retrieval" name more than one paper, so they never mark one."""
    marks = marking_words(DOCUMENTS[1], [DOCUMENTS[0], DOCUMENTS[2]])
    assert "raptor" in marks and "recursive" in marks
    assert "2024" not in marks and "retrieval" not in marks


def test_a_named_document_is_used_only_when_the_question_names_it() -> None:
    """A wrong router pick never narrows the search (2026-12-08 regression guard)."""
    decision = RouteDecision(route="hybrid", document_number=2)
    assert named_document(decision, DOCUMENTS, "How does RAPTOR build its tree?") == "raptor"
    assert named_document(decision, DOCUMENTS, "Who found the body?") is None


def test_search_options_carry_spread_and_document() -> None:
    """Broad means spread with no document filter; a named document narrows the search."""
    broad = RouteDecision(route="hybrid", spread=True, document_number=2)
    options = search_options(broad, DOCUMENTS, "Do RAPTOR and CRAG differ?")
    assert options["spread"] is True and options["document_id"] is None
    named = RouteDecision(route="hybrid", document_number=3)
    options = search_options(named, DOCUMENTS, "What does The Red House Mystery cite?")
    assert options == {"multihop": False, "spread": False, "document_id": "novel"}
