"""Tests for the summary route: chunk loading, the single-call answer, and per-document routing.

The chunk index is a fake client. No provider or OpenSearch
calls are made.
"""

from typing import Any
from uuid import uuid4

import pytest

from app.api import question_router
from app.config.settings import get_settings
from app.rag.routing import summary
from app.rag.storage import vectorstore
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
PROFILE = "Table facts (computed from the stored table, exact):"


class FakeSearchClient:
    """Records the search body and returns scripted hits."""

    def __init__(self, texts: list[str], total: int | None = None) -> None:
        """Keep the hit texts and the reported total."""
        self.texts = texts
        self.total = len(texts) if total is None else total
        self.bodies: list[dict[str, Any]] = []

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return the scripted hits and record the request body."""
        self.bodies.append(body)
        hits = [{"_source": {"text": text}} for text in self.texts]
        return {"hits": {"hits": hits, "total": {"value": self.total}}}


def test_load_chunk_texts_filters_by_document_and_reads_text() -> None:
    """Only the given documents are searched, and only the text field is returned."""
    settings = get_settings()
    client = FakeSearchClient(TEXTS)
    texts, total = vectorstore.load_chunk_texts(client, ["doc-1"], settings)  # type: ignore
    assert texts == TEXTS
    assert total == len(TEXTS)
    body = client.bodies[0]
    terms = {"metadata.source_document_id.keyword": ["doc-1"]}
    assert body["query"] == {"terms": terms}
    assert body["size"] == settings.summary_max_chunks
    assert body["_source"] == [settings.opensearch_text_field]
    assert [list(item)[0] for item in body["sort"]] == [
        "metadata.page",
        "metadata.chunk_index",
    ]


def test_load_chunk_texts_warns_when_more_chunks_exist(monkeypatch: Any) -> None:
    """Chunks beyond the cap are not loaded, and the truncation is logged."""
    logged: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        vectorstore.logger, "warning", lambda event, **kw: logged.append((event, kw))
    )
    client = FakeSearchClient(TEXTS, total=500)
    vectorstore.load_chunk_texts(client, ["doc-1"], get_settings())  # type: ignore
    assert logged == [("summary_chunks_truncated", {"total": 500, "loaded": 3})]


def test_fetch_summary_texts_skips_opensearch_without_documents(monkeypatch: Any) -> None:
    """No document IDs means no chunk search at all."""

    def fail(**kwargs: Any) -> None:
        raise AssertionError("OpenSearch must not be opened")

    monkeypatch.setattr(summary, "OpenSearch", fail)
    assert summary.fetch_summary_texts(get_settings(), []) == ([], 0)


def call_router(
    monkeypatch: Any,
    decision: RouteDecision,
    texts: list[str],
    summarize: Any,
    fetched: list[list[str]] | None = None,
    total: int | None = None,
) -> Answer:
    """Route a question through answer_routed with the summary pieces replaced by fakes."""

    def fetch(settings: Any, document_ids: list[str]) -> tuple[list[str], int]:
        """Record the document IDs asked for, and return the scripted chunks."""
        if fetched is not None:
            fetched.append(document_ids)
        return texts, len(texts) if total is None else total

    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: DATASETS)
    monkeypatch.setattr(question_router, "build_decision_client", lambda settings: object())
    monkeypatch.setattr(question_router, "classify_question", lambda *args: decision)
    monkeypatch.setattr(question_router, "ready_documents", lambda conn, cid: DOCUMENTS)
    monkeypatch.setattr(question_router, "fetch_summary_texts", fetch)
    monkeypatch.setattr(question_router, "context_nodes", lambda conn, doc, n: [])
    monkeypatch.setattr(question_router, "answer_from_tree", summarize)
    monkeypatch.setattr(question_router, "profile_document", lambda *args: PROFILE)
    monkeypatch.setattr(
        question_router,
        "answer_documents",
        lambda conn, emb, cid, body, include, settings: Answer(
            answer="docs", sources=[], retrieved_contexts=None
        ),
    )
    return question_router.answer_routed(
        conn=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Summarize the policy"),
        include_contexts=False,
        settings=get_settings(),
    )


def test_summary_route_summarizes_the_named_document(monkeypatch: Any) -> None:
    """A summary decision summarizes only the document the router named, with no sources."""
    fetched: list[list[str]] = []
    answer = call_router(
        monkeypatch,
        RouteDecision(route="summary", document_number=2),
        TEXTS,
        lambda settings, question, texts, profile="": f"summary of {len(texts)} chunks",
        fetched=fetched,
    )
    assert fetched == [["doc-2"]]
    assert answer.answer == "## report.pdf\n\nsummary of 3 chunks"
    assert answer.sources == []


def test_summary_without_a_named_document_asks_for_one(monkeypatch: Any) -> None:
    """No named document means no chunks are loaded, and the user is asked to name one."""
    fetched: list[list[str]] = []

    def unused(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise AssertionError("summary must not run without a document")

    answer = call_router(
        monkeypatch, RouteDecision(route="summary"), TEXTS, unused, fetched=fetched
    )
    assert fetched == []
    assert "policy.pdf" in answer.answer
    assert "report.pdf" in answer.answer


def test_long_document_without_a_tree_says_the_summary_is_being_prepared(
    monkeypatch: Any,
) -> None:
    """No tree and too many chunks to answer directly: say so, never a partial summary."""

    def unused(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise AssertionError("no summary call without a tree")

    answer = call_router(
        monkeypatch,
        RouteDecision(route="summary", document_number=1),
        TEXTS,
        unused,
        total=224,
    )
    assert "summary of policy.pdf is still being prepared" in answer.answer


def test_summary_failure_falls_back_to_documents(monkeypatch: Any) -> None:
    """If the summary pipeline raises, the question is answered from the documents."""

    def broken(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise RuntimeError("tree failed")

    answer = call_router(
        monkeypatch, RouteDecision(route="summary", document_number=1), TEXTS, broken
    )
    assert answer.answer == "docs"


def test_other_routes_do_not_use_the_summary_pipeline(monkeypatch: Any) -> None:
    """Only the summary route loads chunks for tree_summarize."""

    def unused(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise AssertionError("summary must not run for this route")

    for route in ("hybrid", "sql"):
        answer = call_router(monkeypatch, RouteDecision(route=route), TEXTS, unused)  # type: ignore
        assert answer.answer == "docs"


def test_profile_is_added_to_the_summary_question() -> None:
    """The exact table facts go into the question the single summary call receives."""
    prompt = summary._tree_prompt("Summarize", ["part"], PROFILE)
    assert f"<question>Summarize\n\n{PROFILE}</question>" in prompt
    assert "Part 1:\npart" in prompt


def test_summary_without_profile_keeps_the_question(monkeypatch: Any) -> None:
    """With no table facts the question is sent unchanged."""
    assert summary._with_profile("Summarize", "") == "Summarize"


def test_profile_failure_still_gives_the_summary(monkeypatch: Any) -> None:
    """If the table profile cannot be read, the summary runs without it."""

    def broken(*args: Any) -> str:
        raise RuntimeError("no table")

    monkeypatch.setattr(question_router, "profile_document", broken)
    fetched_profile: list[str] = []

    def summarize(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        """Record the profile the summary received."""
        fetched_profile.append(profile)
        return "summary"

    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: DATASETS)
    monkeypatch.setattr(question_router, "build_decision_client", lambda settings: object())
    monkeypatch.setattr(
        question_router,
        "classify_question",
        lambda *args: RouteDecision(route="summary", document_number=1),
    )
    monkeypatch.setattr(question_router, "ready_documents", lambda conn, cid: DOCUMENTS)
    monkeypatch.setattr(question_router, "fetch_summary_texts", lambda s, ids: (TEXTS, 3))
    monkeypatch.setattr(question_router, "context_nodes", lambda conn, doc, n: [])
    monkeypatch.setattr(question_router, "answer_from_tree", summarize)
    answer = question_router.answer_routed(
        conn=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Summarize the policy"),
        include_contexts=False,
        settings=get_settings(),
    )
    assert answer.answer == "## policy.pdf\n\nsummary"
    assert fetched_profile == [""]


def test_summary_uses_global_search_when_the_document_has_communities(monkeypatch: Any) -> None:
    """With GRAPH_GLOBAL_SEARCH on and communities stored, global search answers, not the tree."""
    monkeypatch.setenv("GRAPH_GLOBAL_SEARCH", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(question_router, "load_communities", lambda settings, doc: ["c1", "c2"])
    monkeypatch.setattr(
        question_router,
        "answer_global",
        lambda settings, question, reports, profile="": f"global over {len(reports)}",
    )
    try:
        answer = call_router(
            monkeypatch,
            RouteDecision(route="summary", document_number=2),
            TEXTS,
            lambda *args, **kwargs: pytest.fail("the tree must not answer"),
        )
    finally:
        get_settings.cache_clear()
    assert answer.answer == "## report.pdf\n\nglobal over 2"
