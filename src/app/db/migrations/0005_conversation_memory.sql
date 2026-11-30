-- Conversation memory now uses LlamaIndex ChatSummaryMemoryBuffer over a chat store.
-- The manual summary columns from 0004 are removed. The transcript stays in messages.
-- conversation_memory is the buffer's working copy. The buffer may rewrite it, so it must
-- never point at the messages table.
ALTER TABLE conversations
    DROP COLUMN summary,
    DROP COLUMN summarized_through_seq;

CREATE TABLE conversation_memory (
    conversation_id UUID PRIMARY KEY REFERENCES conversations (id) ON DELETE CASCADE,
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
