"""The no-evidence reply names what the collection holds, with no model call."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from async_fakes import aresult

from app.guardrails.refusals import answer_outcome
from app.rag.prompts import prompts
from app.rag.routing.catalog import files_line, no_evidence_text
from app.rag.services import hybrid_pipeline
from app.schema import models

pytestmark = pytest.mark.anyio


def _documents(count: int) -> list[models.DocumentSummary]:
    """Build `count` ready documents named d0.pdf, d1.pdf, ..."""
    return [models.DocumentSummary(document_id=str(n), filename=f"d{n}.pdf") for n in range(count)]


def test_no_evidence_text_lists_files_and_cuts_the_list() -> None:
    """The reply keeps the evidence sentence, counts the files, and cuts a long list."""
    text = no_evidence_text(_documents(3), 2)
    assert text.startswith(prompts.INSUFFICIENT_EVIDENCE)
    assert "holds 3 documents: d0.pdf, d1.pdf, and 1 more." in text
    assert no_evidence_text([], 5) == prompts.INSUFFICIENT_EVIDENCE
    assert answer_outcome(text) == "insufficient_evidence"


async def test_ask_with_no_passages_names_the_documents(monkeypatch) -> None:
    """/ask: a search with no passages returns the file list and calls no model."""
    monkeypatch.setattr(hybrid_pipeline, "retrieve_sources", aresult(lambda *args: []))
    monkeypatch.setattr(hybrid_pipeline, "ready_documents", aresult(lambda db, cid: _documents(2)))
    body = models.SearchIn(query="list all the documents")
    answer = await hybrid_pipeline.answer_documents(
        Mock(), Mock(), uuid4(), body, False, Mock(no_evidence_documents=30)
    )
    assert answer.sources == []
    assert "holds 2 documents: d0.pdf, d1.pdf." in answer.answer


def test_the_answer_prompt_names_the_files_and_says_labels_in_passages_are_not_files() -> None:
    """The file line is cut like the no-evidence list, and both instructions carry the rule."""
    assert files_line(_documents(3), 2) == "Files in this collection: d0.pdf, d1.pdf, and 1 more."
    assert files_line([], 5) == ""
    for instruction in (prompts.SYSTEM_INSTRUCTION, prompts.STREAM_INSTRUCTION):
        assert prompts.FILES_RULE in instruction


async def test_the_answer_instruction_ends_with_the_collection_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """answer_instruction appends the file line after the style; an empty collection adds none."""
    lists = [_documents(2), []]

    async def ready_documents(db: object, collection_id: object) -> list:
        """Return the next fake document list."""
        return lists.pop(0)

    monkeypatch.setattr(hybrid_pipeline, "ready_documents", ready_documents)
    settings = Mock(no_evidence_documents=30)
    with_files = await hybrid_pipeline.answer_instruction(Mock(), uuid4(), settings, "BASE", {})
    assert with_files.endswith("Files in this collection: d0.pdf, d1.pdf.")
    empty = await hybrid_pipeline.answer_instruction(Mock(), uuid4(), settings, "BASE", {})
    assert empty == "BASE"
