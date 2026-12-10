"""Conversation memory: LlamaIndex ChatSummaryMemoryBuffer over a PostgreSQL chat store.

The transcript stays in the messages table. The buffer keeps its working copy in
conversation_memory: a SYSTEM summary of older turns followed by recent turns within a token
budget. The buffer rewrites that copy when it summarizes, so it never touches the transcript.
"""

from uuid import UUID

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatSummaryMemoryBuffer
from llama_index.core.storage.chat_store.base import BaseChatStore
from llama_index.core.utils import get_tokenizer
from psycopg.types.json import Jsonb

from app.config.settings import Settings
from app.db.database import connect_async_db
from app.rag.prompts.prompts import MEMORY_SUMMARY_PROMPT
from app.rag.providers.llm import build_llm

ASYNC_ONLY = "PostgresChatStore is async only (no threads on the request path): use a* methods"


class PostgresChatStore(BaseChatStore):
    """Chat store that keeps each conversation's working copy in conversation_memory.

    Each key is a conversation ID. Messages are stored as JSON, oldest first. Every method that
    does work is async; the sync methods LlamaIndex's base class requires refuse to run.
    """

    database_url: str

    @classmethod
    def class_name(cls) -> str:
        """Return the name used when the store is serialized."""
        return "PostgresChatStore"

    async def aget_messages(self, key: str) -> list[ChatMessage]:
        """Return the stored messages for the conversation, oldest first."""
        async with connect_async_db(self.database_url) as db:
            stored = await db.query_value(
                "SELECT messages FROM conversation_memory WHERE conversation_id = %s",
                (UUID(key),),
            )
        return [ChatMessage.model_validate(item) for item in stored or []]

    async def aset_messages(self, key: str, messages: list[ChatMessage]) -> None:
        """Replace the conversation's stored messages with the given list."""
        payload = [message.model_dump(mode="json") for message in messages]
        async with connect_async_db(self.database_url) as db:
            await db.execute(
                """
                INSERT INTO conversation_memory (conversation_id, messages, updated_at)
                VALUES (%s, %s, now())
                ON CONFLICT (conversation_id)
                DO UPDATE SET messages = EXCLUDED.messages, updated_at = now()
                """,
                (UUID(key), Jsonb(payload)),
            )

    async def async_add_message(self, key: str, message: ChatMessage) -> None:
        """Append one message to the conversation's stored messages."""
        payload = [message.model_dump(mode="json")]
        async with connect_async_db(self.database_url) as db:
            await db.execute(
                """
                INSERT INTO conversation_memory (conversation_id, messages, updated_at)
                VALUES (%s, %s, now())
                ON CONFLICT (conversation_id)
                DO UPDATE SET messages = conversation_memory.messages || EXCLUDED.messages,
                              updated_at = now()
                """,
                (UUID(key), Jsonb(payload)),
            )

    async def adelete_messages(self, key: str) -> None:  # type: ignore[override]
        """Remove the conversation's working copy. The next read reseeds it from the transcript."""
        async with connect_async_db(self.database_url) as db:
            await db.execute(
                "DELETE FROM conversation_memory WHERE conversation_id = %s", (UUID(key),)
            )

    async def adelete_message(self, key: str, idx: int) -> ChatMessage | None:
        """Remove one message by index and return it."""
        messages = await self.aget_messages(key)
        if not 0 <= idx < len(messages):
            return None
        removed = messages.pop(idx)
        await self.aset_messages(key, messages)
        return removed

    async def adelete_last_message(self, key: str) -> ChatMessage | None:
        """Remove and return the last stored message."""
        messages = await self.aget_messages(key)
        if not messages:
            return None
        return await self.adelete_message(key, len(messages) - 1)

    async def aget_keys(self) -> list[str]:
        """Return the conversation IDs that have a working copy."""
        async with connect_async_db(self.database_url) as db:
            rows = await db.query("SELECT conversation_id FROM conversation_memory")
        return [str(row["conversation_id"]) for row in rows]

    def get_messages(self, key: str) -> list[ChatMessage]:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)

    def set_messages(self, key: str, messages: list[ChatMessage]) -> None:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)

    def add_message(self, key: str, message: ChatMessage) -> None:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)

    def delete_messages(self, key: str) -> list[ChatMessage] | None:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)

    def delete_message(self, key: str, idx: int) -> ChatMessage | None:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)

    def delete_last_message(self, key: str) -> ChatMessage | None:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)

    def get_keys(self) -> list[str]:
        """Refuse: async only."""
        raise NotImplementedError(ASYNC_ONLY)


class AsyncSummaryMemory(ChatSummaryMemoryBuffer):
    """LlamaIndex's summary buffer with an async get: the same split and prompt, awaited.

    The library's `get` summarizes with a sync model call, which would block the event loop
    (its `aput` shows the same pattern). aset and aget are the async twins of `set` and `get`.
    """

    async def aset(self, messages: list[ChatMessage]) -> None:
        """Replace the stored history."""
        await self.chat_store.aset_messages(self.chat_store_key, messages)

    async def aget(self) -> list[ChatMessage]:
        """Return the history within the token budget, summarizing and storing the rest."""
        history = await self.chat_store.aget_messages(self.chat_store_key)
        if not history:
            return []
        full_text, to_summarize = self._split_messages_summary_or_full_text(history)
        if self.llm is None or not to_summarize:
            updated = full_text
        else:
            updated = [await self._asummarize_oldest(to_summarize), *full_text]
        self._token_count = 0
        await self.aset(updated)
        return updated

    async def _asummarize_oldest(self, to_summarize: list[ChatMessage]) -> ChatMessage:
        """Summarize the messages that no longer fit, as one SYSTEM message."""
        assert self.llm is not None
        if len(to_summarize) == 1 and to_summarize[0].role == MessageRole.SYSTEM:
            return to_summarize[0]  # only the earlier summary: nothing new to add
        prompt = [
            ChatMessage(role=MessageRole.SYSTEM, content=self.summarize_prompt),
            ChatMessage(role=MessageRole.USER, content=self._get_prompt_to_summarize(to_summarize)),
        ]
        reply = await self.llm.achat(prompt)
        return ChatMessage(role=MessageRole.SYSTEM, content=reply.message.content)


def build_memory(settings: Settings, conversation_id: UUID) -> AsyncSummaryMemory:
    """Return the summary buffer for one conversation, backed by the PostgreSQL chat store.

    Summaries use the small summary model from settings.
    """
    return AsyncSummaryMemory(
        token_limit=settings.chat_memory_token_limit,
        llm=build_llm(settings, settings.gemini_summary_model), tokenizer_fn=get_tokenizer(),
        summarize_prompt=MEMORY_SUMMARY_PROMPT,
        chat_store=PostgresChatStore(database_url=settings.database_url),
        chat_store_key=str(conversation_id),
    )


def transcript_as_chat(rows: list[dict[str, str]]) -> list[ChatMessage]:
    """Convert committed transcript rows into chat messages, oldest first."""
    return [ChatMessage(role=MessageRole(row["role"]), content=row["content"]) for row in rows]


def split_memory(messages: list[ChatMessage]) -> tuple[str, list[dict[str, str]]]:
    """Split stored memory into the summary (a leading SYSTEM message) and recent turns."""
    summary = ""
    if messages and messages[0].role == MessageRole.SYSTEM:
        summary = str(messages[0].content or "")
        messages = messages[1:]
    history = [
        {"role": message.role.value, "content": str(message.content or "")} for message in messages
    ]
    return summary, history


async def seed_memory(
    settings: Settings, conversation_id: UUID, rows: list[dict[str, str]]
) -> None:
    """Fill an empty working copy from the transcript, then compact it to the token budget."""
    memory = build_memory(settings, conversation_id)
    await memory.aset(transcript_as_chat(rows))
    await memory.aget()


async def record_turn(
    settings: Settings, conversation_id: UUID, question: str, answer: str
) -> None:
    """Add a saved turn to the working copy and compact it. Summaries call the model once.

    If anything fails, the working copy is deleted so the next read reseeds it from the
    committed transcript. A stale copy is never used.
    """
    try:
        memory = build_memory(settings, conversation_id)
        await memory.aput(ChatMessage(role=MessageRole.USER, content=question))
        await memory.aput(ChatMessage(role=MessageRole.ASSISTANT, content=answer))
        await memory.aget()
    except Exception:
        store = PostgresChatStore(database_url=settings.database_url)
        await store.adelete_messages(str(conversation_id))
        raise
