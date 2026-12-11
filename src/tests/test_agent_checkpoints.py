"""Tests for the run-state checkpoints: the graph saves under the trace ID; the gateway degrades."""

from contextlib import AsyncExitStack, asynccontextmanager

import httpx
import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_agent_research import COLLECTION, ScriptedLlm, grade, models, rag_with

from agents.interfaces import gateway
from agents.llm import schemas
from agents.retrieval.factory import build_rag_client
from agents.supervisor import checkpoints, research
from agents.supervisor.schemas import ResearchDone
from agents.supervisor.state import CitedAnswer
from app.config.settings import Settings


@pytest.mark.anyio
async def test_each_step_is_saved_under_the_trace_id(agent_settings: Settings) -> None:
    """A run leaves its final state, models and all, in the saver under the question's trace ID."""
    seen: list[httpx.Request] = []
    grader = ScriptedLlm(grade(2, 3))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Y [2] and X [1]."))
    rag = build_rag_client(agent_settings, transport=rag_with([[1, 2, 3]], seen))
    saver = InMemorySaver()
    graph = research.build_research_graph(
        rag, agent_settings, models(grader, writer), checkpointer=saver
    )
    events = [
        event async for event in research.stream_research(
            graph, "What is CRAG?", COLLECTION, agent_settings
        )
    ]
    done = next(event for event in events if isinstance(event, ResearchDone))

    config = {"configurable": {"thread_id": done.trace_id}}
    saved = await graph.aget_state(config)
    assert isinstance(saved.values["answer"], CitedAnswer)
    assert saved.values["answer"].text == "Y [1] and X [2]."
    assert len(saved.values["passages"]) == 3
    assert len([item async for item in saver.alist(config)]) >= 4


@pytest.mark.anyio
async def test_gateway_runs_without_a_saver_when_off_or_when_postgres_is_down(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checkpointer is a record of a run: off or unreachable, the gateway still starts."""

    @asynccontextmanager
    async def unreachable(settings: Settings):
        """Fail the way psycopg does when the server cannot be reached."""
        raise psycopg.OperationalError("connection refused")
        yield

    monkeypatch.setattr(checkpoints, "open_checkpointer", unreachable)
    off = agent_settings.model_copy(update={"agent_checkpoints": False})
    on = agent_settings.model_copy(update={"agent_checkpoints": True})
    async with AsyncExitStack() as stack:
        assert await gateway.open_saver(stack, off) is None
        assert await gateway.open_saver(stack, on) is None
