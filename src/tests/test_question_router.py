"""Tests for routing answers to the table, multistep, or document pipelines.

No provider calls: the decision model, tables, search, and generation are fakes.
"""

from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from async_fakes import aresult, fake_decision_client
from fastapi import HTTPException
from route_patches import patch_routes

from app.api import question_router
from app.config.settings import get_settings
from app.rag.prompts import prompts
from app.rag.routing.classifier import RouterAnswerInvalid, RouterUnavailable
from app.rag.services import multistep_pipeline
from app.schema import models

pytestmark = pytest.mark.anyio


DATASETS = [
    models.DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    )
]


def document_answer(text: str) -> models.Answer:
    """Return a document answer."""
    return models.Answer(answer=text, sources=[], retrieved_contexts=None)


async def call_router(
    monkeypatch: Any, decision: models.RouteDecision, *,
    datasets: list[models.DatasetSummary] | None = None, table: Any = None,
    documents: Any = None, client: Any = "configured", include_contexts: bool = False,
) -> models.Answer:
    """Call answer_routed with the decision and each pipeline replaced by a fake."""
    patch_routes(monkeypatch, "list_datasets", aresult(lambda conn, cid: datasets or DATASETS))
    patch_routes(
        monkeypatch, "open_decision_client",
        fake_decision_client(object() if client == "configured" else None),
    )
    patch_routes(monkeypatch, "classify_question", aresult(lambda *args, **kwargs: decision))
    patch_routes(monkeypatch, "ready_documents", aresult(lambda conn, cid: []))
    patch_routes(monkeypatch, "build_plan_llm", _PlanLLM.build)
    patch_routes(
        monkeypatch, "answer_from_dataset",
        aresult(table or (lambda **kwargs: _Table("12 from the table"))),
    )
    patch_routes(
        monkeypatch, "answer_documents",
        aresult(
            documents
            or (lambda c, e, i, body, inc, s, **_: document_answer(f"docs: {body.query}"))
        ),
    )
    return await question_router.answer_routed(
        db=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=models.SearchIn(query="Total revenue?"),
        include_contexts=include_contexts,
        settings=get_settings(),
    )


class _PlanLLM:
    """A plan-and-execute model that records each thinking level it was built with."""

    levels: list[str] = []

    @classmethod
    def build(
        cls, settings: Any, level: str, model: str = "", timeout_ms: int | None = None
    ) -> "_PlanLLM":
        """Record the level and return a model that echoes a fixed reply."""
        cls.levels.append(level)
        return cls()

    async def acomplete(self, prompt: str) -> Any:
        """Return a reply with the extracted value or final answer."""
        return type("Reply", (), {"text": "SYN-1"})()


class _Table:
    """A table result with the answer text, as answer_from_dataset returns it."""

    def __init__(self, answer: str, value: Any = None) -> None:
        self.answer = answer
        self.value = value


async def test_hybrid_route_uses_document_answer(monkeypatch: Any) -> None:
    """A hybrid decision returns the document answer, labeled hybrid."""
    answer = await call_router(monkeypatch, models.RouteDecision(route="hybrid"))
    assert answer.answer == "docs: Total revenue?"
    assert answer.route == "hybrid"


async def test_sql_route_uses_the_table_answer(monkeypatch: Any) -> None:
    """A sql decision returns the table answer, with no passage sources."""
    answer = await call_router(monkeypatch, models.RouteDecision(route="sql", dataset_number=1))
    assert answer.answer == "12 from the table"
    assert answer.sources == []
    assert answer.route == "sql"


async def _no_documents(*args: Any) -> models.Answer:
    """Document search must not run for a table question."""
    raise AssertionError("document search ran")


async def test_failed_table_is_a_502_never_a_document_answer(monkeypatch: Any) -> None:
    """If the table query fails, /ask reports a 502 naming the file; documents are not searched."""

    async def broken(**kwargs: Any) -> None:
        raise RuntimeError("code failed")

    decision = models.RouteDecision(route="sql", dataset_number=1)
    with pytest.raises(HTTPException) as caught:
        await call_router(monkeypatch, decision, table=broken, documents=_no_documents)
    assert caught.value.status_code == 502
    assert "sales.xlsx" in str(caught.value.detail)
    assert "d_aaa" not in str(caught.value.detail)


def cited_answer(text: str) -> models.Answer:
    """Return a document answer with one cited passage, as a found answer has."""
    passage = models.Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="guide.pdf", page=1, text="t", score=1.0
    )
    source = models.CitedPassage(source_id=1, passage=passage, rerank_score=0.9)
    return models.Answer(answer=text, sources=[source], retrieved_contexts=None)


def bridge_plan() -> models.QueryPlan:
    """Step 1 finds a patient in table 1; step 2 looks that patient up in the documents."""
    return models.QueryPlan(
        steps=[
            models.PlanStep(id=1, question="Top patient?", source="table", table_number=1),
            models.PlanStep(
                id=2, question="Category for {patient}?", source="documents", depends_on=[1],
                inputs=[models.StepInput(name="patient", step=1)],
            ),
        ]
    )


async def run_plan_route(
    monkeypatch: Any, plan: models.QueryPlan, table: Any, documents: Any
) -> tuple[models.Answer, list[Any]]:
    """Route a multistep question through a fixed plan; return the answer and step results."""
    seen: list[Any] = []
    patch_routes(monkeypatch, "plan_question", aresult(lambda *args: plan))
    patch_routes(monkeypatch, "synthesize",
        aresult(lambda llm, question, results: seen.extend(results) or "final"),
    )
    answer = await call_router(
        monkeypatch, models.RouteDecision(route="multistep"), table=table, documents=documents,
    )
    return answer, seen


async def test_bridge_step_gets_the_table_value(monkeypatch: Any) -> None:
    """Step 2 runs after step 1 and its question carries step 1's value."""
    asked: list[str] = []
    answer, results = await run_plan_route(
        monkeypatch,
        bridge_plan(),
        table=lambda **kwargs: _Table("Computed from the table:\n\nSYN-1", value="SYN-1"),
        documents=lambda c, e, i, body, inc, s, **_: (
            asked.append(body.query) or cited_answer("Health data [1]")
        ),
    )
    assert answer.answer == "final"
    assert asked == ["Category for SYN-1?"]
    assert [result.status for result in results] == ["ok", "ok"]


async def test_not_found_step_blocks_the_next_step(monkeypatch: Any) -> None:
    """When step 1 finds nothing, step 2 never runs and is marked blocked."""
    asked: list[str] = []
    _, results = await run_plan_route(
        monkeypatch,
        bridge_plan(),
        table=lambda **kwargs: None,
        documents=lambda c, e, i, body, inc, s, **_: (
            asked.append(body.query) or cited_answer("x")
        ),
    )
    assert asked == []
    assert [result.status for result in results] == ["not_found", "blocked"]


async def test_failed_plan_is_a_502_never_a_document_answer(monkeypatch: Any) -> None:
    """If planning fails, /ask reports a 502; the documents are not searched."""

    async def broken(*args: Any) -> models.QueryPlan:
        raise RuntimeError("down")

    patch_routes(monkeypatch, "plan_question", broken)
    with pytest.raises(HTTPException) as caught:
        await call_router(
            monkeypatch, models.RouteDecision(route="multistep"), documents=_no_documents
        )
    assert caught.value.status_code == 502
    assert caught.value.detail == multistep_pipeline.PLAN_FAILED


async def test_missing_key_fails_with_503_not_documents(monkeypatch: Any) -> None:
    """With no API key the question fails with 503; it is never sent to document search."""
    with pytest.raises(HTTPException) as caught:
        await call_router(
            monkeypatch, models.RouteDecision(route="sql", dataset_number=1), client=None,
            documents=_no_documents,
        )
    assert caught.value.status_code == 503
    assert caught.value.detail == prompts.ROUTER_UNAVAILABLE


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (RouterUnavailable("TypeSafeRateLimitError"), 503, prompts.ROUTER_UNAVAILABLE),
        (RouterAnswerInvalid("router_table_unknown"), 502, prompts.ROUTER_INVALID),
    ],
)
async def test_router_failure_fails_the_question_not_documents(
    monkeypatch: Any, error: Exception, status: int, detail: str,
) -> None:
    """A router still busy after retries (503) or an unusable answer (502) never searches."""
    async def failing(*args: Any, **kwargs: Any) -> models.RouteDecision:
        """Raise the router failure."""
        raise error

    patch_routes(monkeypatch, "list_datasets", aresult(lambda conn, cid: DATASETS))
    patch_routes(monkeypatch, "ready_documents", aresult(lambda conn, cid: []))
    patch_routes(monkeypatch, "open_decision_client", fake_decision_client(object()))
    patch_routes(monkeypatch, "classify_question", failing)
    patch_routes(monkeypatch, "answer_documents", _no_documents)
    with pytest.raises(HTTPException) as caught:
        await question_router.answer_routed(
            None, None, uuid4(), models.SearchIn(query="Q?"), False, Mock(),  # type: ignore[arg-type]
        )
    assert (caught.value.status_code, caught.value.detail) == (status, detail)
