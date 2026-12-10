"""Tests for the summary route: every chunk is read, SummaryIndex tree_summarize answers, and the
router summarizes the named document.

A fake LLM records every prompt, so the tests count model calls. The chunk store is a fake.
No provider or Neo4j calls are made.
"""

from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from async_fakes import aresult, fake_decision_client
from fastapi import HTTPException
from llama_index.core.llms import (
    CompletionResponse,
    CompletionResponseGen,
    CustomLLM,
    LLMMetadata,
)
from route_patches import patch_routes

from app.api import question_router
from app.config.settings import get_settings
from app.observability.metrics import current_stage
from app.rag.prompts import prompts
from app.rag.services import summary_pipeline
from app.schema.models import Answer, DatasetSummary, DocumentSummary, RouteDecision, SearchIn

pytestmark = pytest.mark.anyio

DATASETS = [
    DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    )
]
DOCUMENTS = [
    DocumentSummary(document_id="doc-1", filename="policy.pdf"),
    DocumentSummary(document_id="doc-2", filename="report.pdf"),
]
TEXTS = ["Alpha report text.", "Beta report text.", "Gamma report text."]


class RecordingLLM(CustomLLM):
    """A fake model with a set context window that records every prompt it gets."""

    window: int = 100_000
    prompts: list[str] = []
    stages: list[str] = []

    @property
    def metadata(self) -> LLMMetadata:
        """Report the context window tree_summarize packs the chunks by."""
        return LLMMetadata(context_window=self.window, num_output=64, model_name="fake")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        """Record the prompt and stage, and answer with its call number."""
        self.prompts.append(prompt)
        self.stages.append(current_stage())
        return CompletionResponse(text=f"answer {len(self.prompts)}")

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        """Record the prompt and stream a two-piece answer."""
        self.prompts.append(prompt)

        def pieces() -> Iterator[CompletionResponse]:
            """Yield the answer in two deltas."""
            yield CompletionResponse(text="Final ", delta="Final ")
            yield CompletionResponse(text="Final answer.", delta="answer.")

        return pieces()


def use_llm(monkeypatch: Any, window: int = 100_000) -> RecordingLLM:
    """Make the summary route use a fresh recording model."""
    llm = RecordingLLM(window=window, prompts=[], stages=[])
    monkeypatch.setattr(summary_pipeline, "summary_llm", lambda settings: llm)
    return llm


async def test_whole_document_that_fits_is_one_call(monkeypatch: Any) -> None:
    """All chunks, in order, with the question, go into a single call."""
    llm = use_llm(monkeypatch)
    text = await summary_pipeline.answer_summary(get_settings(), "Summarize it", TEXTS)
    assert text == "answer 1"
    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    positions = [prompt.index(chunk) for chunk in TEXTS]
    assert positions == sorted(positions)
    assert "<question>Summarize it</question>" in prompt
    assert prompts.SUMMARY_INSTRUCTIONS in prompt


async def test_long_document_is_read_in_several_calls_then_merged(monkeypatch: Any) -> None:
    """When the chunks do not fit one prompt, every chunk is still read and the parts merged."""
    llm = use_llm(monkeypatch, window=1000)
    chunks = [f"Chunk {number} " + "word " * 120 for number in range(12)]
    text = await summary_pipeline.answer_summary(get_settings(), "Summarize it", chunks)
    assert len(llm.prompts) > 2
    first_level = [p for p in llm.prompts if "Chunk " in p]
    for number in range(12):
        assert any(f"Chunk {number} " in prompt for prompt in first_level)
    assert "answer 1" in llm.prompts[-1]
    assert text == f"answer {len(llm.prompts)}"


async def call_router(
    monkeypatch: Any, decision: RouteDecision, texts: list[str], summarize: Any,
    fetched: list[str] | None = None,
) -> Answer:
    """Route a question through answer_routed with the summary pieces replaced by fakes."""

    async def load(settings: Any, document_id: str) -> list[str]:
        """Record the document asked for, and return the scripted chunks."""
        if fetched is not None:
            fetched.append(document_id)
        return texts

    patch_routes(monkeypatch, "list_datasets", aresult(lambda conn, cid: DATASETS))
    patch_routes(monkeypatch, "open_decision_client", fake_decision_client(object()))
    patch_routes(monkeypatch, "classify_question", aresult(lambda *args, **kwargs: decision))
    patch_routes(monkeypatch, "ready_documents", aresult(lambda conn, cid: DOCUMENTS))
    patch_routes(monkeypatch, "load_document_texts", load)
    patch_routes(monkeypatch, "answer_summary", aresult(summarize))
    patch_routes(monkeypatch, "summary_focus", aresult(lambda settings, q, name: "focused"))
    patch_routes(monkeypatch, "answer_documents",
        aresult(lambda conn, emb, cid, body, include, settings: Answer(
            answer="docs", sources=[], retrieved_contexts=None
        )),
    )
    return await question_router.answer_routed(
        db=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Summarize the policy"),
        include_contexts=False,
        settings=get_settings(),
    )


async def test_summary_without_a_named_document_asks_for_one(monkeypatch: Any) -> None:
    """No named document means no chunks are loaded, and the user is asked to name one."""
    fetched: list[str] = []

    def unused(settings: Any, question: str, texts: Any) -> str:
        raise AssertionError("summary must not run without a document")

    answer = await call_router(
        monkeypatch, RouteDecision(route="summary"), TEXTS, unused, fetched=fetched
    )
    assert fetched == []
    assert "policy.pdf" in answer.answer
    assert "report.pdf" in answer.answer


async def test_summary_failure_is_a_502_not_a_document_answer(monkeypatch: Any) -> None:
    """If the summary pipeline raises, /ask gets a 502 naming the file; no hybrid fallback."""

    def broken(settings: Any, question: str, texts: Any) -> str:
        raise RuntimeError("summary failed")

    with pytest.raises(HTTPException) as raised:
        await call_router(
            monkeypatch, RouteDecision(route="summary", document_number=1), TEXTS, broken
        )
    assert raised.value.status_code == 502
    assert "policy.pdf" in str(raised.value.detail)
    assert "RuntimeError" in str(raised.value.detail)
