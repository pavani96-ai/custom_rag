"""Tests for the summary route: chunk loading, the SummaryIndex pipeline, and per-document routing.

The LLM is LlamaIndex's MockLLM and the chunk index is a fake client. No provider or OpenSearch
calls are made.
"""

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from llama_index.core.llms import MockLLM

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


def test_summary_engine_keeps_every_chunk_node(monkeypatch: Any) -> None:
    """SummaryIndex keeps one node per chunk, so tree_summarize sees the whole set."""
    monkeypatch.setattr(summary, "build_llm", lambda settings, **kwargs: MockLLM())
    engine = summary.build_summary_engine(get_settings(), TEXTS)
    assert len(engine.retriever.retrieve("Summarize the reports")) == len(TEXTS)


class FakeLLM:
    """Records every extraction prompt and returns a note that names the batch."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> Any:
        """Return an object with a text field, as LlamaIndex LLMs do."""
        self.prompts.append(prompt)
        return SimpleNamespace(text=f"note {len(self.prompts)}")


def test_map_step_runs_one_call_per_batch_in_order(monkeypatch: Any) -> None:
    """Five chunks in batches of two make three extraction calls, and the notes keep their order."""
    llm = FakeLLM()
    monkeypatch.setattr(summary, "build_llm", lambda settings, **kwargs: llm)
    texts = ["c1", "c2", "c3", "c4", "c5"]
    settings = get_settings().model_copy(update={"summary_map_batch": 2, "summary_map_workers": 1})
    notes = summary.extract_notes(settings, texts)
    assert notes == ["note 1", "note 2", "note 3"]
    assert len(llm.prompts) == 3
    assert llm.prompts[0].endswith("c1\n\nc2")
    assert llm.prompts[2].endswith("c5")


def test_small_document_skips_the_map_step(monkeypatch: Any) -> None:
    """A document that fits one batch is summarized directly, with no extraction calls."""
    llm = FakeLLM()
    monkeypatch.setattr(summary, "build_llm", lambda settings, **kwargs: llm)
    assert summary.notes_for(get_settings(), TEXTS) == TEXTS
    assert llm.prompts == []


def test_summary_template_carries_the_instructions() -> None:
    """The final prompt starts with the summary instructions and keeps the question and context."""
    template = summary._summary_template().template
    assert template.startswith(summary.SUMMARY_INSTRUCTIONS)
    assert "{query_str}" in template and "{context_str}" in template


def test_answer_summary_returns_text(monkeypatch: Any) -> None:
    """The summary answer is the tree_summarize text, with no provider call beyond the LLM."""
    monkeypatch.setattr(summary, "build_llm", lambda settings, **kwargs: MockLLM(max_tokens=20))
    answer = summary.answer_summary(get_settings(), "Summarize the reports", TEXTS)
    assert isinstance(answer, str)
    assert answer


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
    monkeypatch.setattr(question_router, "answer_summary", summarize)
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


def test_truncated_summary_says_it_is_partial(monkeypatch: Any) -> None:
    """When the document has more chunks than were loaded, the answer says so."""
    answer = call_router(
        monkeypatch,
        RouteDecision(route="summary", document_number=1),
        TEXTS,
        lambda settings, question, texts, profile="": "partial summary",
        total=224,
    )
    assert answer.answer.startswith("## policy.pdf\n\npartial summary")
    assert "covers 3 of 224 chunks of policy.pdf" in answer.answer


def test_summary_failure_falls_back_to_documents(monkeypatch: Any) -> None:
    """If the summary pipeline raises, the question is answered from the documents."""

    def broken(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise RuntimeError("tree failed")

    answer = call_router(
        monkeypatch, RouteDecision(route="summary", document_number=1), TEXTS, broken
    )
    assert answer.answer == "docs"


def test_summary_without_chunks_falls_back_to_documents(monkeypatch: Any) -> None:
    """A document with no loaded chunks is answered from the documents, not the summary."""

    def unused(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise AssertionError("summary must not run without chunks")

    answer = call_router(monkeypatch, RouteDecision(route="summary", document_number=1), [], unused)
    assert answer.answer == "docs"


def test_other_routes_do_not_use_the_summary_pipeline(monkeypatch: Any) -> None:
    """Only the summary route loads chunks for tree_summarize."""

    def unused(settings: Any, question: str, texts: Any, profile: str = "") -> str:
        raise AssertionError("summary must not run for this route")

    for route in ("hybrid", "sql"):
        answer = call_router(monkeypatch, RouteDecision(route=route), TEXTS, unused)  # type: ignore
        assert answer.answer == "docs"


def test_profile_is_added_to_the_summary_question(monkeypatch: Any) -> None:
    """The exact table facts reach the summary engine as part of the question."""
    sent: list[str] = []

    class Engine:
        """Records the question the summary engine receives."""

        def query(self, question: str) -> str:
            """Return a fixed answer and keep the question."""
            sent.append(question)
            return "done"

    monkeypatch.setattr(summary, "notes_for", lambda settings, texts: texts)
    monkeypatch.setattr(summary, "build_summary_engine", lambda settings, texts: Engine())
    answer = summary.answer_summary(get_settings(), "Summarize", TEXTS, profile=PROFILE)
    assert answer == "done"
    assert sent == [f"Summarize\n\n{PROFILE}"]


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
    monkeypatch.setattr(question_router, "answer_summary", summarize)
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


def test_stream_summary_streams_the_final_call(monkeypatch: Any) -> None:
    """The streaming engine's pieces are returned as they come, with the profile in the query."""
    from llama_index.core.base.response.schema import StreamingResponse

    built: list[bool] = []
    sent: list[str] = []

    class Engine:
        """Returns a streaming response for the question."""

        def query(self, question: str) -> StreamingResponse:
            """Keep the question and stream two pieces."""
            sent.append(question)
            return StreamingResponse(response_gen=iter(["Returns ", "30 days."]))

    def build(settings: Any, texts: list[str], streaming: bool = False) -> Engine:
        """Record whether streaming was asked for."""
        built.append(streaming)
        return Engine()

    monkeypatch.setattr(summary, "notes_for", lambda settings, texts: texts)
    monkeypatch.setattr(summary, "build_summary_engine", build)
    pieces = summary.stream_summary(get_settings(), "Summarize", TEXTS, profile=PROFILE)
    assert list(pieces) == ["Returns ", "30 days."]
    assert built == [True]
    assert sent == [f"Summarize\n\n{PROFILE}"]
