-- Cached generic summary per document (owner's decision, 2026-12-07: generic + focus).
--
-- A plain "summarize X" question is answered from here with no model call; a question that asks
-- for a specific part still runs tree_summarize at question time and is not stored. identity is
-- a hash of the document's chunk texts in order, the summary model, and the summary prompt
-- version, so a reingest or a prompt change never serves a stale summary. Deleting a document
-- removes its summaries.

CREATE TABLE document_summaries (
    document_id UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    identity TEXT NOT NULL,
    model TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, identity)
);
