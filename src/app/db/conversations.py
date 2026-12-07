"""PostgreSQL access for chat conversations, messages, and the original-file lookup.

All queries are parameterized. Each function takes a Db and does not commit except where it
opens its own transaction.
"""

from uuid import UUID

from psycopg.types.json import Jsonb

from app.db.database import Db


def conversation_title(
    db: Db, conversation_id: UUID, collection_id: UUID, user_id: UUID
) -> str | None:
    """Return the title when the conversation belongs to this user and collection, else None."""
    return db.query_value(
        "SELECT title FROM conversations WHERE id = %s AND collection_id = %s AND user_id = %s",
        (conversation_id, collection_id, user_id),
    )


def collection_prompt_settings(db: Db, collection_id: UUID) -> dict:
    """Return the response preferences and author instructions that shape answers."""
    row = db.query_one(
        "SELECT response_preferences, instructions FROM collections WHERE id = %s",
        (collection_id,),
    )
    if row is None:
        return {}
    return {**row["response_preferences"], "instructions": row["instructions"]}


def create_conversation(
    db: Db, *, conversation_id: UUID, workspace_id: str, collection_id: UUID, user_id: UUID,
    title: str,
) -> None:
    """Insert a conversation row. Messages are added when a turn completes."""
    db.execute(
        """
        INSERT INTO conversations (id, workspace_id, collection_id, user_id, title)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (conversation_id, workspace_id, collection_id, user_id, title),
    )


def all_messages(db: Db, conversation_id: UUID) -> list[dict[str, str]]:
    """Return every committed message, oldest first, as role and content pairs."""
    return db.query(
        "SELECT role, content FROM messages WHERE conversation_id = %s ORDER BY seq",
        (conversation_id,),
    )


def save_turn(
    db: Db, *, conversation_id: UUID, question: str, answer: str, citations: list[dict],
) -> str:
    """Store the question and answer as the next two messages. Return the answer's ID."""
    with db.transaction():
        last_seq = _last_sequence(db, conversation_id)
        _insert_user_message(db, conversation_id, last_seq + 1, question)
        return _insert_assistant_message(db, conversation_id, last_seq + 2, answer, citations)


def _last_sequence(db: Db, conversation_id: UUID) -> int:
    """Return the highest message sequence number in the conversation, or 0 when empty."""
    return db.query_value(
        "SELECT COALESCE(MAX(seq), 0) FROM messages WHERE conversation_id = %s",
        (conversation_id,),
    )


def _insert_user_message(db: Db, conversation_id: UUID, seq: int, question: str) -> None:
    """Insert the user's question at the given sequence number."""
    db.execute(
        """
        INSERT INTO messages (id, conversation_id, seq, role, content)
        VALUES (gen_random_uuid(), %s, %s, 'user', %s)
        """,
        (conversation_id, seq, question),
    )


def _insert_assistant_message(
    db: Db, conversation_id: UUID, seq: int, answer: str, citations: list[dict],
) -> str:
    """Insert the assistant's answer with its citations and return the new message ID."""
    message_id = db.query_value(
        """
        INSERT INTO messages (id, conversation_id, seq, role, content, citations)
        VALUES (gen_random_uuid(), %s, %s, 'assistant', %s, %s)
        RETURNING id
        """,
        (conversation_id, seq, answer, Jsonb(citations)),
    )
    return str(message_id)


def list_conversations(db: Db, collection_id: UUID, user_id: UUID) -> list[dict]:
    """Return the user's conversations in this collection that have at least one message."""
    return db.query(
        """
        SELECT c.id, c.title, c.created_at FROM conversations c
        WHERE c.collection_id = %s AND c.user_id = %s
          AND EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)
        ORDER BY c.created_at DESC
        """,
        (collection_id, user_id),
    )


def delete_conversation(
    db: Db, conversation_id: UUID, collection_id: UUID, user_id: UUID
) -> bool:
    """Delete the user's conversation in this collection; messages and memory cascade.

    Returns False when no such conversation belongs to this user and collection.
    """
    deleted = db.execute(
        "DELETE FROM conversations WHERE id = %s AND collection_id = %s AND user_id = %s",
        (conversation_id, collection_id, user_id),
    )
    return deleted > 0


def conversation_messages(db: Db, conversation_id: UUID) -> list[dict]:
    """Return every message in the conversation, in order."""
    return db.query(
        """
        SELECT id, role, content, citations, created_at FROM messages
        WHERE conversation_id = %s ORDER BY seq
        """,
        (conversation_id,),
    )


def document_storage_key(db: Db, collection_id: UUID, document_id: UUID) -> str | None:
    """Return the stored original's key when the document belongs to the collection."""
    return db.query_value(
        "SELECT storage_key FROM documents WHERE id = %s AND collection_id = %s",
        (document_id, collection_id),
    )
