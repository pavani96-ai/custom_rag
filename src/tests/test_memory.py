"""Conversation memory: summary buffer compaction, working-copy recovery, and prompt input.

No test calls Gemini or PostgreSQL. The model is a counting fake, the buffer uses an in-memory
chat store, and failures are injected to check recovery. Provider calls are counted.
"""

from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest
from llama_index.core.base.llms.types import ChatResponse
from llama_index.core.llms import ChatMessage, MessageRole, MockLLM
from llama_index.core.memory import ChatSummaryMemoryBuffer
from llama_index.core.storage.chat_store import SimpleChatStore
from route_patches import patch_routes

from app.api import answer_pipeline
from app.rag.memory import memory as memory_module

pytestmark = pytest.mark.anyio


class CountingLLM(MockLLM):
    """Model stand-in that counts chat calls and always replies with one fixed text."""

    reply: str = "Summary"
    chat_calls: int = 0

    def __init__(self, reply: str = "Summary") -> None:
        """Set the fixed reply after the base model is built."""
        super().__init__()
        self.reply = reply

    def chat(self, messages: list[ChatMessage], **kwargs: object) -> ChatResponse:
        """Count the call and return the fixed reply."""
        self.chat_calls += 1
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=self.reply))


def counting_llm(reply: str) -> CountingLLM:
    """Return a counting model that replies with the given text."""
    return CountingLLM(reply)


def small_buffer(llm: CountingLLM) -> ChatSummaryMemoryBuffer:
    """Return a buffer with a token budget small enough that a few messages overflow it."""
    return ChatSummaryMemoryBuffer(
        token_limit=30, llm=llm, tokenizer_fn=memory_module.get_tokenizer(),
        summarize_prompt=memory_module.MEMORY_SUMMARY_PROMPT, chat_store=SimpleChatStore(),
        chat_store_key="conversation",
    )


def long_text(label: str) -> str:
    """Return a message long enough to use a real share of the small token budget."""
    return f"{label} " + "word " * 12


def test_buffer_summarizes_overflow_once_and_keeps_recent_turns() -> None:
    """Overflow is summarized with one model call. The summary leads, recent turns follow."""
    llm = counting_llm("Summary of earlier turns.")
    buffer = small_buffer(llm)
    for label in ["one", "two", "three", "four"]:
        buffer.put(ChatMessage(role=MessageRole.USER, content=long_text(label)))

    compacted = buffer.get()

    assert llm.chat_calls == 1
    assert compacted[0].role == MessageRole.SYSTEM
    assert compacted[0].content == "Summary of earlier turns."
    assert compacted[-1].content == long_text("four")


async def test_record_turn_failure_clears_the_working_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """If memory cannot be updated, the working copy is deleted so it is reseeded later."""
    cleared: list[str] = []

    def failing_llm(settings: object, model: str | None = None) -> None:
        raise psycopg.OperationalError("database went away")

    async def fake_delete(self: object, key: str) -> None:
        cleared.append(key)

    monkeypatch.setattr(memory_module, "build_llm", failing_llm)
    monkeypatch.setattr(memory_module.PostgresChatStore, "adelete_messages", fake_delete)
    conversation_id = uuid4()
    settings = Mock(database_url="postgresql://unused")

    with pytest.raises(psycopg.OperationalError):
        await memory_module.record_turn(settings, conversation_id, "q", "a")

    assert cleared == [str(conversation_id)]


async def test_memory_failure_does_not_fail_the_saved_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A memory error during a turn is logged and the turn still completes."""

    async def broken_record(
        settings: object, conversation_id: object, question: str, answer: str
    ) -> None:
        raise psycopg.OperationalError("connection lost")

    patch_routes(monkeypatch, "record_turn", broken_record)

    await answer_pipeline._record_memory_safely(Mock(), uuid4(), "q", "a")


async def test_save_turn_numbers_both_messages_after_the_last_one() -> None:
    """save_turn awaits each step: the question takes the next sequence, then the answer."""
    from contextlib import asynccontextmanager

    from app.db import conversations

    inserted: list[tuple[str, int]] = []

    class FakeDb:
        """Answers the sequence lookup with 4 and records each insert's role and sequence."""

        @asynccontextmanager
        async def transaction(self):  # noqa: ANN202
            """Stand in for the transaction block."""
            yield

        async def query_value(self, sql: str, params: tuple) -> object:
            """Return the last sequence, or the new message ID for the assistant insert."""
            if "MAX(seq)" in sql:
                return 4
            inserted.append(("assistant", params[1]))
            return "message-id"

        async def execute(self, sql: str, params: tuple) -> None:
            """Record the user insert."""
            inserted.append(("user", params[1]))

    message_id = await conversations.save_turn(
        FakeDb(), conversation_id=uuid4(), question="q", answer="a", citations=[],
    )

    assert message_id == "message-id"
    assert inserted == [("user", 5), ("assistant", 6)]
