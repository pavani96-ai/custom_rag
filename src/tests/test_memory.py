"""Conversation memory: summary buffer compaction, working-copy recovery, and prompt input.

No test calls Gemini or PostgreSQL. The model is a counting fake, the buffer uses an in-memory
chat store, and failures are injected to check recovery. Provider calls are counted.
"""

import json
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest
from llama_index.core.base.llms.types import ChatResponse
from llama_index.core.llms import ChatMessage, MessageRole, MockLLM
from llama_index.core.memory import ChatSummaryMemoryBuffer
from llama_index.core.storage.chat_store import SimpleChatStore

from app.api import answer_pipeline
from app.rag.memory import memory as memory_module
from app.utils.chat import build_contents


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
        token_limit=30,
        llm=llm,
        tokenizer_fn=memory_module.get_tokenizer(),
        summarize_prompt=memory_module.SUMMARY_PROMPT,
        chat_store=SimpleChatStore(),
        chat_store_key="conversation",
    )


def long_text(label: str) -> str:
    """Return a message long enough to use a real share of the small token budget."""
    return f"{label} " + "word " * 12


def test_split_memory_separates_summary_from_recent_turns() -> None:
    """A leading SYSTEM message is the summary. The rest is history with role strings."""
    stored = [
        ChatMessage(role=MessageRole.SYSTEM, content="Scope agreed."),
        ChatMessage(role=MessageRole.USER, content="What is the budget?"),
        ChatMessage(role=MessageRole.ASSISTANT, content="It is 40k [1]."),
    ]

    summary, history = memory_module.split_memory(stored)

    assert summary == "Scope agreed."
    assert history == [
        {"role": "user", "content": "What is the budget?"},
        {"role": "assistant", "content": "It is 40k [1]."},
    ]


def test_split_memory_without_summary_returns_all_turns() -> None:
    """Before the first compaction there is no summary, so every stored turn is history."""
    stored = [ChatMessage(role=MessageRole.USER, content="hi")]

    summary, history = memory_module.split_memory(stored)

    assert summary == ""
    assert history == [{"role": "user", "content": "hi"}]


def test_transcript_rows_become_chat_messages() -> None:
    """Committed rows convert to chat messages with the same roles and text."""
    rows = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]

    messages = memory_module.transcript_as_chat(rows)

    assert [m.role for m in messages] == [MessageRole.USER, MessageRole.ASSISTANT]
    assert [m.content for m in messages] == ["q", "a"]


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


def test_buffer_makes_no_model_call_when_nothing_overflows() -> None:
    """Short history stays verbatim, so reading it costs no provider call."""
    llm = counting_llm("unused")
    buffer = ChatSummaryMemoryBuffer(
        token_limit=500,
        llm=llm,
        tokenizer_fn=memory_module.get_tokenizer(),
        chat_store=SimpleChatStore(),
        chat_store_key="conversation",
    )
    buffer.put(ChatMessage(role=MessageRole.USER, content="short question"))

    buffer.get()

    assert llm.chat_calls == 0


def test_record_turn_failure_clears_the_working_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """If memory cannot be updated, the working copy is deleted so it is reseeded later."""
    cleared: list[str] = []

    def failing_llm(settings: object, model: str | None = None) -> None:
        raise psycopg.OperationalError("database went away")

    def fake_delete(self: object, key: str) -> None:
        cleared.append(key)

    monkeypatch.setattr(memory_module, "build_llm", failing_llm)
    monkeypatch.setattr(memory_module.PostgresChatStore, "delete_messages", fake_delete)
    conversation_id = uuid4()
    settings = Mock(database_url="postgresql://unused")

    with pytest.raises(psycopg.OperationalError):
        memory_module.record_turn(settings, conversation_id, "q", "a")

    assert cleared == [str(conversation_id)]


def test_memory_failure_does_not_fail_the_saved_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A memory error during a turn is logged and the turn still completes."""

    def broken_record(
        settings: object, conversation_id: object, question: str, answer: str
    ) -> None:
        raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(answer_pipeline, "record_turn", broken_record)

    answer_pipeline._record_memory_safely(Mock(), uuid4(), "q", "a")


def test_prompt_contains_the_summary_as_data() -> None:
    """The prompt payload carries the summary next to the recent history."""
    history = [{"role": "user", "content": "recent"}]

    payload = json.loads(build_contents("next?", history, [], summary="Scope agreed."))

    assert payload["conversation_summary"] == "Scope agreed."
    assert payload["history"] == history
