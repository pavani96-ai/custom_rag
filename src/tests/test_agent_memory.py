"""Tests for conversation memory: condense a follow-up, keep the last turns, fold older ones."""

import json
from uuid import UUID, uuid4

import httpx
import pytest
from agent_fixtures import COLLECTION_ID
from langgraph.checkpoint.memory import InMemorySaver
from test_agent_gateway import ask
from test_agent_research import ScriptedLlm, grade, models, rag_with

from agents.cache import answer_cache
from agents.exceptions import ModelOutputError
from agents.llm import history, schemas
from agents.retrieval.factory import build_rag_client
from agents.supervisor import research
from agents.supervisor.schemas import ResearchDone
from agents.supervisor.state import Turn
from app.config.settings import Settings

COLLECTION = UUID(COLLECTION_ID)
pytestmark = pytest.mark.anyio


def written(text: str) -> schemas.DraftAnswer:
    """Return a writer reply that answers with the text."""
    return schemas.DraftAnswer(answerable=True, text=text)


async def converse(
    settings: Settings, grader: ScriptedLlm, writer: ScriptedLlm, questions: list[str],
    conversation: UUID, collection: UUID = COLLECTION,
) -> tuple[research.MeshGraph, list[httpx.Request], list[ResearchDone]]:
    """Ask the questions in order on one conversation over a graph with an in-memory saver."""
    seen: list[httpx.Request] = []
    rag = build_rag_client(settings, transport=rag_with([[1, 2, 3]], seen))
    graph = research.build_research_graph(
        rag, settings, models(grader, writer), checkpointer=InMemorySaver()
    )
    done = []
    for question in questions:
        async for event in research.stream_research(
            graph, question, collection, settings, conversation
        ):
            if isinstance(event, ResearchDone):
                done.append(event)
    return graph, seen, done


async def test_memory_calls_are_skipped_or_bounded(agent_settings: Settings) -> None:
    """No history means no model call; a summary over the word cap or a long question is refused."""
    quiet = ScriptedLlm()
    question, cost = await history.condense_question(quiet, "What is CRAG?", "", [], agent_settings)
    assert (question, cost, quiet.prompts) == ("What is CRAG?", 0.0, [])

    turns = [Turn(question="a?", answer="b")]
    long_summary = ScriptedLlm(schemas.HistorySummary(summary="word " * 500))
    with pytest.raises(ModelOutputError):
        await history.summarize_turns(long_summary, "", turns, agent_settings)
    long_question = ScriptedLlm(schemas.StandaloneQuestion(question="x" * 5000))
    with pytest.raises(ModelOutputError):
        await history.condense_question(long_question, "and it?", "", turns, agent_settings)


async def test_a_follow_up_is_searched_as_a_standalone_question(agent_settings: Settings) -> None:
    """Turn 2 is condensed with turn 1 in the prompt, and its search uses the condensed text."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 3})
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.StandaloneQuestion(question="What data does CRAG use?"),
        grade(1, 2, 3),
    )
    writer = ScriptedLlm(written("CRAG corrects retrieval [1]."), written("It uses PopQA [1]."))
    _, seen, done = await converse(
        settings, grader, writer, ["What is CRAG?", "What data does it use?"], uuid4()
    )

    assert "What is CRAG?" in grader.prompts[1] and "CRAG corrects retrieval" in grader.prompts[1]
    searched = [json.loads(request.content)["query"] for request in seen]
    assert searched == ["What is CRAG?", "What data does CRAG use?"]
    assert done[1].steps == done[0].steps + 1  # the condense step; no step count carried over


async def test_old_turns_fold_into_a_summary_and_the_last_ones_stay(
    agent_settings: Settings,
) -> None:
    """With two turns kept, the third question folds the first into the summary."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 2})
    grader = ScriptedLlm(
        grade(1, 2, 3),
        schemas.StandaloneQuestion(question="Q2 standalone?"), grade(1, 2, 3),
        schemas.StandaloneQuestion(question="Q3 standalone?"), grade(1, 2, 3),
        schemas.HistorySummary(summary="The user asked about CRAG."),
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."), written("A3 [1]."))
    conversation = uuid4()
    graph, _, _ = await converse(
        settings, grader, writer, ["Q1?", "Q2?", "Q3?"], conversation
    )

    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert [turn.question for turn in saved["history"]] == ["Q2?", "Q3?"]
    assert saved["summary"] == "The user asked about CRAG."
    assert "Q1?" in grader.prompts[-1] and "Q2?" not in grader.prompts[-1]


async def test_a_failed_summary_keeps_every_turn_for_the_next_try(
    agent_settings: Settings,
) -> None:
    """If the summary call fails the answer stands and no turn is dropped."""
    settings = agent_settings.model_copy(update={"agent_history_turns": 1})
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.StandaloneQuestion(question="Q2 standalone?"), grade(1, 2, 3),
        schemas.HistorySummary(summary="word " * 500),
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."))
    conversation = uuid4()
    graph, _, done = await converse(settings, grader, writer, ["Q1?", "Q2?"], conversation)

    saved = (await graph.aget_state({"configurable": {"thread_id": str(conversation)}})).values
    assert done[1].answer.text == "A2 [1]."
    assert [turn.question for turn in saved["history"]] == ["Q1?", "Q2?"]
    assert not saved.get("summary")


async def test_another_collections_conversation_is_not_continued(
    agent_settings: Settings,
) -> None:
    """A conversation ID used with a different collection starts over: no condense call."""
    other = UUID("00000000-0000-4000-8000-0000000000aa")
    grader = ScriptedLlm(grade(1, 2, 3), grade(1, 2, 3))
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."))
    seen: list[httpx.Request] = []
    rag = build_rag_client(agent_settings, transport=rag_with([[1, 2, 3]], seen))
    graph = research.build_research_graph(
        rag, agent_settings, models(grader, writer), checkpointer=InMemorySaver()
    )
    conversation = uuid4()
    for collection in (COLLECTION, other):
        async for _ in research.stream_research(
            graph, "Q?", collection, agent_settings, conversation
        ):
            pass
    assert len(grader.prompts) == 2 and "Summary of the earlier" not in grader.prompts[1]


class UntouchedCache(answer_cache.AnswerCache):
    """A cache that fails the test if a conversation with history reaches it."""

    def __init__(self) -> None:
        """Skip the Redis store: nothing may call it."""

    async def key(self, question: str, collection_id: UUID) -> str:
        """Fail: a follow-up must not be looked up."""
        raise AssertionError("the cache was used for a follow-up")


async def test_a_follow_up_never_touches_the_answer_cache(agent_settings: Settings) -> None:
    """With history in the conversation the cache is skipped, so a follow-up is not mistaken."""
    grader = ScriptedLlm(
        grade(1, 2, 3), schemas.StandaloneQuestion(question="Standalone?"), grade(1, 2, 3)
    )
    writer = ScriptedLlm(written("A1 [1]."), written("A2 [1]."))
    conversation = uuid4()
    graph, _, _ = await converse(agent_settings, grader, writer, ["Q1?"], conversation)
    events = [
        event async for event in answer_cache.stream_cached(
            UntouchedCache(), graph, "And it?", COLLECTION, agent_settings, conversation
        )
    ]
    assert isinstance(events[-1], ResearchDone) and events[-1].answer.text == "A2 [1]."


async def test_the_done_event_carries_the_conversation_id(agent_settings: Settings) -> None:
    """The gateway starts a conversation when none is given and returns the ID to send back."""
    writer = ScriptedLlm(written("Found [1]."), written("Found [1]."))
    grader = ScriptedLlm(grade(1, 2, 3), grade(1, 2, 3))
    _, events = await ask(agent_settings, rag_with([[1, 2, 3]], []), grader, writer)
    started = events[-1][1]["conversation_id"]
    assert UUID(started)

    writer = ScriptedLlm(written("Found [1]."))
    grader = ScriptedLlm(grade(1, 2, 3))
    _, events = await ask(
        agent_settings, rag_with([[1, 2, 3]], []), grader, writer, conversation_id=started
    )
    assert events[-1][1]["conversation_id"] == started
