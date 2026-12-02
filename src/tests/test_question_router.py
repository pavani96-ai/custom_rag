"""Tests for routing answers to documents, a table, or a multi-step mix. No provider calls."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from app.api import question_router
from app.config.settings import get_settings
from app.rag.routing.composed import PART_FAILED, Part
from app.schema.models import (
    Answer,
    CitedPassage,
    DatasetSummary,
    Passage,
    RouteDecision,
    SearchIn,
    SubQuestion,
)

DATASETS = [
    DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    )
]


def passage_source(source_id: int, text: str) -> CitedPassage:
    """Build a cited passage with a fresh chunk ID."""
    passage = Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="notes.pdf", page=1, text=text, score=0.5
    )
    return CitedPassage(source_id=source_id, passage=passage, rerank_score=0.9)


def document_answer(text: str, sources: list[CitedPassage] | None = None) -> Answer:
    """Return a document answer with the given sources."""
    return Answer(answer=text, sources=sources or [], retrieved_contexts=None)


def run_answer(monkeypatch: Any, decision: RouteDecision, datasets=None) -> Answer:
    """Call answer_routed with the router, datasets, and document path replaced by fakes."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: datasets or DATASETS)
    monkeypatch.setattr(question_router, "build_llm", lambda settings, model=None: object())
    monkeypatch.setattr(question_router, "classify_question", lambda llm, q, ds: decision)
    monkeypatch.setattr(
        question_router,
        "answer_documents",
        lambda conn, emb, cid, body, include, settings: document_answer("from documents"),
    )
    return question_router.answer_routed(
        conn=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Total revenue?"),
        include_contexts=False,
        settings=get_settings(),
    )


def test_documents_route_uses_document_answer(monkeypatch: Any) -> None:
    """A documents decision returns the document answer unchanged."""
    answer = run_answer(monkeypatch, RouteDecision(route="documents"))
    assert answer.answer == "from documents"


def test_table_route_returns_table_answer(monkeypatch: Any) -> None:
    """A table decision asks the dataset for its answer and returns it without sources."""
    seen: dict[str, Any] = {}

    def fake_table(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return type("Result", (), {"answer": "Total is 15.00", "code": "", "row_count": 2})()

    monkeypatch.setattr(question_router, "answer_from_dataset", fake_table)
    answer = run_answer(monkeypatch, RouteDecision(route="table", dataset_number=1))
    assert answer.answer == "Total is 15.00"
    assert answer.sources == []
    assert seen["table_name"] == "d_aaa"


def test_table_route_without_result_falls_back_to_documents(monkeypatch: Any) -> None:
    """If the table query finds nothing, the question uses document search."""
    monkeypatch.setattr(question_router, "answer_from_dataset", lambda **kwargs: None)
    answer = run_answer(monkeypatch, RouteDecision(route="table", dataset_number=1))
    assert answer.answer == "from documents"


def test_table_query_error_falls_back_to_documents(monkeypatch: Any) -> None:
    """A failing table query does not fail the turn; document search answers instead."""

    def boom(**kwargs: Any) -> None:
        raise RuntimeError("generated code failed")

    monkeypatch.setattr(question_router, "answer_from_dataset", boom)
    answer = run_answer(monkeypatch, RouteDecision(route="table", dataset_number=1))
    assert answer.answer == "from documents"


def test_router_failure_falls_back_to_documents(monkeypatch: Any) -> None:
    """If the router model cannot be built, the question uses document search."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: DATASETS)

    def no_model(settings: Any, model: Any = None) -> None:
        raise RuntimeError("no key")

    monkeypatch.setattr(question_router, "build_llm", no_model)
    monkeypatch.setattr(
        question_router,
        "answer_documents",
        lambda conn, emb, cid, body, include, settings: document_answer("from documents"),
    )
    answer = question_router.answer_routed(
        conn=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Q?"),
        include_contexts=False,
        settings=get_settings(),
    )
    assert answer.answer == "from documents"


def composed_decision(route: str, *parts: SubQuestion) -> RouteDecision:
    """Build a parallel or multistep router decision."""
    return RouteDecision(route=route, sub_questions=list(parts))  # type: ignore[arg-type]


def run_composed(monkeypatch: Any, decision: RouteDecision, documents: Any, table: Any = None):
    """Run answer_routed on a composed decision with fake documents, tables, and synthesis."""
    seen: dict[str, Any] = {}

    def fake_combine(*, settings: Any, question: str, parts: list[Part]) -> str:
        seen["parts"] = parts
        return "combined answer"

    @contextmanager
    def fake_connection(settings: Any) -> Iterator[None]:
        yield None

    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: DATASETS)
    monkeypatch.setattr(question_router, "build_llm", lambda settings, model=None: object())
    monkeypatch.setattr(question_router, "classify_question", lambda llm, q, ds: decision)
    monkeypatch.setattr(question_router, "answer_documents", documents)
    monkeypatch.setattr(question_router, "combine_parts", fake_combine)
    monkeypatch.setattr(question_router, "_open_branch_connection", fake_connection)
    if table is not None:
        monkeypatch.setattr(question_router, "answer_from_dataset", table)
    answer = question_router.answer_routed(
        conn=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Top product and policy?"),
        include_contexts=False,
        settings=get_settings(),
    )
    return answer, seen


def fake_table_result(answer: str) -> Any:
    """Return a table query that always answers with the given text."""

    def run(**kwargs: Any) -> Any:
        return type("Result", (), {"answer": answer, "code": "", "row_count": 1})()

    return run


def test_parallel_route_answers_every_part_in_order(monkeypatch: Any) -> None:
    """Each parallel part gets its own answer, in the order the router gave them."""
    decision = composed_decision(
        "parallel",
        SubQuestion(text="total revenue", source="table", dataset_number=1),
        SubQuestion(text="leave policy", source="documents"),
    )
    documents = lambda conn, emb, cid, body, include, settings: document_answer(  # noqa: E731
        f"docs: {body.query}", [passage_source(1, "policy")]
    )
    answer, seen = run_composed(
        monkeypatch, decision, documents, table=fake_table_result("revenue is 15")
    )
    assert answer.answer == "combined answer"
    assert [p.answer for p in seen["parts"]] == ["revenue is 15", "docs: leave policy"]


def test_parallel_sources_come_from_document_parts_only(monkeypatch: Any) -> None:
    """Table parts add no sources, and document sources are renumbered across parts."""
    shared = passage_source(1, "shared text")
    decision = composed_decision(
        "parallel",
        SubQuestion(text="policy one", source="documents"),
        SubQuestion(text="policy two", source="documents"),
    )
    documents = lambda conn, emb, cid, body, include, settings: document_answer(  # noqa: E731
        "text", [shared]
    )
    answer, _ = run_composed(monkeypatch, decision, documents)
    assert [source.source_id for source in answer.sources] == [1]


def test_multistep_route_passes_earlier_answers_to_later_parts(monkeypatch: Any) -> None:
    """A dependent part sees the previous answer, so the chain carries the result forward."""
    questions: list[str] = []

    def documents(conn, emb, cid, body, include, settings) -> Answer:
        questions.append(body.query)
        return document_answer(f"answer {len(questions)}")

    decision = composed_decision(
        "multistep",
        SubQuestion(text="which product sold most", source="documents"),
        SubQuestion(text="what does the complaint note say", source="documents"),
    )
    _, seen = run_composed(monkeypatch, decision, documents)
    assert questions[0] == "which product sold most"
    assert questions[1].startswith("what does the complaint note say")
    assert "answer 1" in questions[1]
    assert [p.answer for p in seen["parts"]] == ["answer 1", "answer 2"]


def test_failed_part_is_marked_and_other_parts_still_answer(monkeypatch: Any) -> None:
    """A part that raises is marked unanswered; the other part still gives its answer."""

    def documents(conn, emb, cid, body, include, settings) -> Answer:
        if body.query == "broken":
            raise RuntimeError("search down")
        return document_answer("fine")

    decision = composed_decision(
        "parallel",
        SubQuestion(text="broken", source="documents"),
        SubQuestion(text="fine question", source="documents"),
    )
    _, seen = run_composed(monkeypatch, decision, documents)
    assert [p.answer for p in seen["parts"]] == [PART_FAILED, "fine"]


def test_table_part_falls_back_to_documents_when_table_fails(monkeypatch: Any) -> None:
    """A table part whose query fails is answered from documents instead."""

    def boom(**kwargs: Any) -> None:
        raise RuntimeError("generated code failed")

    decision = composed_decision(
        "parallel",
        SubQuestion(text="total", source="table", dataset_number=1),
        SubQuestion(text="policy", source="documents"),
    )
    documents = lambda conn, emb, cid, body, include, settings: document_answer(  # noqa: E731
        f"docs: {body.query}"
    )
    _, seen = run_composed(monkeypatch, decision, documents, table=boom)
    assert seen["parts"][0].answer == "docs: total"


def test_routed_question_without_parts_uses_documents(monkeypatch: Any) -> None:
    """A composed route with no parts is answered by document search."""
    decision = RouteDecision(route="parallel")
    documents = lambda conn, emb, cid, body, include, settings: document_answer(  # noqa: E731
        "from documents"
    )
    answer, _ = run_composed(monkeypatch, decision, documents)
    assert answer.answer == "from documents"
