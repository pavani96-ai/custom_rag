"""Tests for the summary route: every chunk is read, SummaryIndex tree_summarize answers, and the
router summarizes the named document.

A fake LLM records every prompt, so the tests count model calls. The chunk index is a fake
client. No provider or OpenSearch calls are made.
"""

from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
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


def test_whole_document_that_fits_is_one_call(monkeypatch: Any) -> None:
    """All chunks, in order, with the question, go into a single call."""
    llm = use_llm(monkeypatch)
    text = summary_pipeline.answer_summary(get_settings(), "Summarize it", TEXTS)
    assert text == "answer 1"
    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    positions = [prompt.index(chunk) for chunk in TEXTS]
    assert positions == sorted(positions)
    assert "<question>Summarize it</question>" in prompt
    assert prompts.SUMMARY_INSTRUCTIONS in prompt


def test_long_document_is_read_in_several_calls_then_merged(monkeypatch: Any) -> None:
    """When the chunks do not fit one prompt, every chunk is still read and the parts merged."""
    llm = use_llm(monkeypatch, window=1000)
    chunks = [f"Chunk {number} " + "word " * 120 for number in range(12)]
    text = summary_pipeline.answer_summary(get_settings(), "Summarize it", chunks)
    assert len(llm.prompts) > 2
    first_level = [p for p in llm.prompts if "Chunk " in p]
    for number in range(12):
        assert any(f"Chunk {number} " in prompt for prompt in first_level)
    assert "answer 1" in llm.prompts[-1]
    assert text == f"answer {len(llm.prompts)}"


def test_summary_calls_are_labeled_with_the_summary_stage(monkeypatch: Any) -> None:
    """Every summary call runs inside llm_stage("summary"), so llm_usage is labeled."""
    llm = use_llm(monkeypatch, window=1000)
    chunks = [f"Chunk {number} " + "word " * 120 for number in range(12)]
    summary_pipeline.answer_summary(get_settings(), "Summarize it", chunks)
    assert len(llm.stages) > 2
    assert set(llm.stages) == {"summary"}


def test_stream_summary_yields_the_final_call(monkeypatch: Any) -> None:
    """Chat streams the last call's deltas after one call over all the chunks."""
    llm = use_llm(monkeypatch)
    deltas = list(summary_pipeline.stream_summary(get_settings(), "Summarize it", TEXTS))
    assert deltas == ["Final ", "answer."]
    assert len(llm.prompts) == 1


class PagedSearchClient:
    """Returns one document's chunks a page at a time, as search_after paging expects."""

    def __init__(self, count: int) -> None:
        """Keep how many chunks the document has."""
        self.count = count
        self.calls = 0

    def close(self) -> None:
        """Nothing to close."""

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return the next page of chunk hits."""
        self.calls += 1
        start = body["search_after"][0] + 1 if "search_after" in body else 0
        end = min(start + body["size"], self.count)
        hits = [
            {
                "_source": {"text": f"chunk {n}", "metadata": {"chunk_id": f"c{n}"}},
                "sort": [n],
            }
            for n in range(start, end)
        ]
        return {"hits": {"hits": hits}}


def test_every_chunk_is_loaded_with_no_cap(monkeypatch: Any, fake_search_client: Any) -> None:
    """A document with more chunks than one page is read in full, in order."""
    client = PagedSearchClient(1_234)
    monkeypatch.setattr(summary_pipeline, "search_client", fake_search_client(client))
    texts = summary_pipeline.load_document_texts(get_settings(), "doc-1")
    assert len(texts) == 1_234
    assert texts[0] == "chunk 0" and texts[-1] == "chunk 1233"
    assert client.calls == 1_234 // get_settings().opensearch_page_size + 1


def call_router(
    monkeypatch: Any, decision: RouteDecision, texts: list[str], summarize: Any,
    fetched: list[str] | None = None,
) -> Answer:
    """Route a question through answer_routed with the summary pieces replaced by fakes."""

    def load(settings: Any, document_id: str) -> list[str]:
        """Record the document asked for, and return the scripted chunks."""
        if fetched is not None:
            fetched.append(document_id)
        return texts

    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: DATASETS)
    patch_routes(monkeypatch, "build_decision_client", lambda settings: object())
    patch_routes(monkeypatch, "classify_question", lambda *args, **kwargs: decision)
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: DOCUMENTS)
    patch_routes(monkeypatch, "load_document_texts", load)
    patch_routes(monkeypatch, "answer_summary", summarize)
    patch_routes(monkeypatch, "summary_focus", lambda settings, q, name: "focused")
    patch_routes(monkeypatch, "answer_documents",
        lambda conn, emb, cid, body, include, settings: Answer(
            answer="docs", sources=[], retrieved_contexts=None
        ),
    )
    return question_router.answer_routed(
        db=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Summarize the policy"),
        include_contexts=False,
        settings=get_settings(),
    )


def test_summary_route_summarizes_the_named_document(monkeypatch: Any) -> None:
    """A summary decision reads all chunks of only the named document, with no sources."""
    fetched: list[str] = []
    answer = call_router(
        monkeypatch, RouteDecision(route="summary", document_number=2), TEXTS,
        lambda settings, question, texts: f"summary of {len(texts)} chunks", fetched=fetched,
    )
    assert fetched == ["doc-2"]
    assert answer.answer == "## report.pdf\n\nsummary of 3 chunks"
    assert answer.sources == []


def test_summary_without_a_named_document_asks_for_one(monkeypatch: Any) -> None:
    """No named document means no chunks are loaded, and the user is asked to name one."""
    fetched: list[str] = []

    def unused(settings: Any, question: str, texts: Any) -> str:
        raise AssertionError("summary must not run without a document")

    answer = call_router(
        monkeypatch, RouteDecision(route="summary"), TEXTS, unused, fetched=fetched
    )
    assert fetched == []
    assert "policy.pdf" in answer.answer
    assert "report.pdf" in answer.answer


def test_document_with_no_text_says_so(monkeypatch: Any) -> None:
    """No chunks: say there is no text, and make no model call."""

    def unused(settings: Any, question: str, texts: Any) -> str:
        raise AssertionError("no summary call without text")

    answer = call_router(monkeypatch, RouteDecision(route="summary", document_number=1), [], unused)
    assert answer.answer == "No text was found in policy.pdf to summarize."


def test_summary_failure_is_a_502_not_a_document_answer(monkeypatch: Any) -> None:
    """If the summary pipeline raises, /ask gets a 502 naming the file; no hybrid fallback."""

    def broken(settings: Any, question: str, texts: Any) -> str:
        raise RuntimeError("summary failed")

    with pytest.raises(HTTPException) as raised:
        call_router(monkeypatch, RouteDecision(route="summary", document_number=1), TEXTS, broken)
    assert raised.value.status_code == 502
    assert "policy.pdf" in str(raised.value.detail)
    assert "RuntimeError" in str(raised.value.detail)


def test_other_routes_do_not_use_the_summary_pipeline(monkeypatch: Any) -> None:
    """Only the summary route loads chunks for tree_summarize."""

    def unused(settings: Any, question: str, texts: Any) -> str:
        raise AssertionError("summary must not run for this route")

    answer = call_router(monkeypatch, RouteDecision(route="hybrid"), TEXTS, unused)
    assert answer.answer == "docs"


def testsummary_llm_uses_the_summary_answer_model_when_set(monkeypatch: Any) -> None:
    """The summary answer model overrides GEMINI_MODEL; empty falls back to it."""
    seen: list[str] = []

    def fake_build_llm(settings: Any, model: str | None = None, **_: Any) -> str:
        """Record the model the summary route asks for."""
        seen.append(model or "")
        return "llm"

    monkeypatch.setattr(summary_pipeline, "build_llm", fake_build_llm)
    settings = get_settings().model_copy(
        update={"summary_answer_model": "flash-lite-x", "gemini_model": "flash-y"}
    )
    summary_pipeline.summary_llm(settings)
    summary_pipeline.summary_llm(settings.model_copy(update={"summary_answer_model": ""}))
    assert seen == ["flash-lite-x", "flash-y"]


def test_summary_prompt_asks_for_an_overview_not_a_section_dump() -> None:
    """Owner (2026-12-07): a short whole-document overview with the ending, no section dump."""
    rules = prompts.SUMMARY_INSTRUCTIONS
    assert "Do not go section by section" in rules
    assert "how it is resolved and ends" in rules
    assert "Cover every section" not in rules
    assert "completed only" not in rules, "example phrases get copied into answers"
    assert "main results with the numbers it reports" in rules
    assert "describe each one as the document does" in rules
    assert "nothing from your own knowledge" in rules


def test_summary_prompt_keeps_the_documents_hedging() -> None:
    """The summary may not strengthen claims or move a figure to another rule."""
    assert prompts.HEDGING_RULE in prompts.SUMMARY_INSTRUCTIONS
    assert "never write solves" in prompts.HEDGING_RULE
    assert "outcome or conclusion" not in prompts.SUMMARY_INSTRUCTIONS
