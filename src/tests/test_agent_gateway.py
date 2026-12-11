"""Tests for the QueryMesh gateway: the research run as server-sent events."""

import json
from typing import Any

import httpx
import pytest
from agent_fixtures import COLLECTION_ID
from test_agent_research import ScriptedLlm, grade, models, rag_with

from agents.interfaces.gateway import create_app
from agents.llm.prompts import ACCESS_DENIED, SIGN_IN_REJECTED, SIGN_IN_REQUIRED
from agents.llm.schemas import DraftAnswer, QueryRewrite
from agents.retrieval.auth import UserTokenFirst, user_token_scope
from agents.retrieval.factory import build_rag_client
from agents.supervisor.research import build_research_graph
from app.config.settings import Settings

pytestmark = pytest.mark.anyio


def parse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Split an SSE body into (event, data) pairs."""
    events = []
    for frame in filter(None, body.split("\n\n")):
        head, data = frame.split("\n", 1)
        events.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


async def ask(
    settings: Settings, transport: httpx.MockTransport, grader, writer,
    headers: dict[str, str] | None = None, gateway: Settings | None = None, **body,
):
    """Post one question to a gateway over the mock RAG and scripted models; return the events.

    `gateway` gives the gateway its own settings (the RAG client keeps `settings`).
    """
    rag = build_rag_client(settings, transport=transport)
    graph = build_research_graph(rag, settings, models(grader, writer))
    app = create_app(gateway or settings, graph)
    payload = {"query": "What is CRAG?", "collection_id": COLLECTION_ID, **body}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as client:
        response = await client.post("/query/stream", json=payload, headers=headers)
    return response, parse_events(response.text) if response.status_code == 200 else []


async def test_a_run_streams_each_step_then_the_cited_answer(agent_settings: Settings) -> None:
    """A "not enough" grade shows a second search; `done` carries each cited passage's text."""
    grader = ScriptedLlm(
        grade(1, total=2, sufficient=False, missing="the dataset"),
        QueryRewrite(query="CRAG dataset"),
        grade(1, 3, total=3),
    )
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Found [1][2]."))
    seen: list[httpx.Request] = []
    response, events = await ask(
        agent_settings, rag_with([[1, 2], [2, 3]], seen), grader, writer
    )

    assert response.headers["content-type"].startswith("text/event-stream")
    steps = [(d["step"], d["next"]) for name, d in events if name == "status"]
    assert steps == [
        ("start", "retrieve"), ("retrieve", "grade"), ("grade", "rewrite"),
        ("rewrite", "retrieve"), ("retrieve", "grade"), ("grade", "synthesize"),
    ]
    counts = [(d["found"], d["kept"]) for name, d in events if name == "status"]
    assert counts == [(None, None), (2, None), (2, 1), (None, None), (3, None), (3, 2)]
    texts = [d["text"] for name, d in events if name == "status"]
    assert texts[1] == "Searched: 2 passages" and texts[2] == "Checked: kept 1 of 2"
    name, done = events[-1]
    assert name == "done" and done["limited_by"] is None
    assert [(c["marker"], c["page"], c["text"]) for c in done["citations"]] == [
        (1, 1, "Text 1."), (2, 3, "Text 3."),
    ]
    assert done["answer"] == "Found [1][2]."


async def test_a_rag_failure_is_one_error_event_with_the_rag_message(
    agent_settings: Settings,
) -> None:
    """The RAG refuses the search: the run ends with an `error` event, not a broken stream."""
    refuse = httpx.MockTransport(lambda r: httpx.Response(400, json={"detail": "Bad question."}))
    _, events = await ask(agent_settings, refuse, ScriptedLlm(), ScriptedLlm())
    assert events[-1] == ("error", {"detail": "RAG search failed: Bad question."})


async def test_an_unexpected_failure_hides_its_details(agent_settings: Settings) -> None:
    """A model that fails in a way nobody planned gives the generic message only."""
    seen: list[httpx.Request] = []
    _, events = await ask(agent_settings, rag_with([[1]], seen), ScriptedLlm(), ScriptedLlm())
    assert events[-1] == ("error", {"detail": "The research run could not be completed."})


async def test_an_empty_question_is_refused(agent_settings: Settings) -> None:
    """The body is validated: an empty query is a 422 and nothing runs."""
    seen: list[httpx.Request] = []
    response, _ = await ask(
        agent_settings, rag_with([[1]], seen), ScriptedLlm(), ScriptedLlm(), query=""
    )
    assert response.status_code == 422 and seen == []


async def test_sign_in_required_refuses_a_request_without_a_token_before_any_call(
    agent_settings: Settings,
) -> None:
    """In cloud mode or with the flag on, no bearer token is 401: no RAG call, no model call."""
    required = [
        agent_settings.model_copy(update={"gateway_require_sign_in": True}),
        agent_settings.model_copy(update={"app_mode": "cloud"}),
    ]
    for gateway in required:
        seen: list[httpx.Request] = []
        grader = ScriptedLlm()
        response, _ = await ask(
            agent_settings, rag_with([[1]], seen), grader, ScriptedLlm(), gateway=gateway,
            headers={"Authorization": "Basic abc"},
        )
        assert response.status_code == 401
        assert response.json() == {"detail": SIGN_IN_REQUIRED}
        assert seen == [] and grader.prompts == []


async def test_the_callers_token_is_the_one_the_rag_receives(agent_settings: Settings) -> None:
    """Every RAG call of the run carries exactly the caller's bearer token, and no other."""
    gateway = agent_settings.model_copy(update={"gateway_require_sign_in": True})
    grader = ScriptedLlm(
        grade(1, total=2, sufficient=False, missing="x"), QueryRewrite(query="again"),
        grade(1, 2, total=2),
    )
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Found [1]."))
    seen: list[httpx.Request] = []
    _, events = await ask(
        agent_settings, rag_with([[1, 2], [1, 2]], seen), grader, writer, gateway=gateway,
        headers={"Authorization": "Bearer user-id-token"},
    )
    assert events[-1][0] == "done"
    assert len(seen) == 2
    assert {r.headers["authorization"] for r in seen} == {"Bearer user-id-token"}


async def test_local_mode_without_a_token_still_works_and_sends_none(
    agent_settings: Settings,
) -> None:
    """Sign-in is off by default locally: the run answers and the RAG gets no Authorization."""
    grader = ScriptedLlm(grade(1, total=1))
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Found [1]."))
    seen: list[httpx.Request] = []
    _, events = await ask(agent_settings, rag_with([[1]], seen), grader, writer)
    assert events[-1][0] == "done"
    assert "authorization" not in seen[0].headers


async def test_a_rag_refusal_of_the_token_ends_the_run_as_a_refusal(
    agent_settings: Settings,
) -> None:
    """A RAG 401 (forged or expired token) or 403 is an `error` event with a fixed text."""
    gateway = agent_settings.model_copy(update={"gateway_require_sign_in": True})
    expected = {401: SIGN_IN_REJECTED, 403: ACCESS_DENIED}
    for status, text in expected.items():
        refuse = httpx.MockTransport(
            lambda r, s=status: httpx.Response(s, json={"detail": "Sign in to continue."})
        )
        grader = ScriptedLlm()
        _, events = await ask(
            agent_settings, refuse, grader, ScriptedLlm(), gateway=gateway,
            headers={"Authorization": "Bearer forged"},
        )
        assert events[-1] == ("error", {"detail": text, "status": status})
        assert grader.prompts == []  # the RAG refused the first search, before any model call


async def test_the_user_token_is_used_only_inside_its_scope() -> None:
    """Inside the scope the user's token wins; outside it the service token is used."""

    class Service:
        """A service-identity provider."""

        async def token(self) -> str | None:
            """Return the service token."""
            return "service-token"

    tokens = UserTokenFirst(Service())
    with user_token_scope("user-token"):
        assert await tokens.token() == "user-token"
    assert await tokens.token() == "service-token"


async def test_a_collection_that_is_not_research_is_refused_before_anything_runs(
    agent_settings: Settings,
) -> None:
    """Query Mesh runs on research collections only: another gets one error event, no search."""
    seen: list[httpx.Request] = []
    rag = build_rag_client(agent_settings, transport=rag_with([[1]], seen))
    graph = build_research_graph(rag, agent_settings, models(ScriptedLlm(), ScriptedLlm()))
    checked: list[object] = []

    async def not_research(collection_id: object) -> bool:
        """Say no, and note which collection was asked about."""
        checked.append(collection_id)
        return False

    app = create_app(agent_settings, graph, research_check=not_research)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as client:
        response = await client.post(
            "/query/stream", json={"query": "What is CRAG?", "collection_id": COLLECTION_ID}
        )
    events = parse_events(response.text)
    assert [name for name, _ in events] == ["error"] and "Research collection" in response.text
    assert seen == [] and [str(item) for item in checked] == [COLLECTION_ID]
