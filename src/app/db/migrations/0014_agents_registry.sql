-- QueryMesh's registry of ingested arXiv papers (owner, 2026-12-09: its own schema and role).
--
-- The agents (src/agents) write here and nowhere else: they connect with the normal login, then
-- SET ROLE agents_rw, which can use only the agents schema. A paper is one row per
-- (arxiv_id, version); a newer version is a new row, and the older row becomes superseded. The
-- RAG document id is a plain column, not a foreign key: the agents never read the RAG tables.

CREATE SCHEMA agents;

CREATE TABLE agents.papers (
    arxiv_id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version >= 1),
    collection_id UUID NOT NULL,
    rag_document_id UUID,
    status TEXT NOT NULL CHECK (status IN ('ingested', 'duplicate', 'failed', 'timeout', 'superseded')),
    error TEXT,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (arxiv_id, version)
);

CREATE ROLE agents_rw NOLOGIN;
GRANT USAGE ON SCHEMA agents TO agents_rw;
GRANT SELECT, INSERT, UPDATE ON agents.papers TO agents_rw;
-- The login the API and agents use may switch into the role.
DO $$
BEGIN
    EXECUTE format('GRANT agents_rw TO %I', current_user);
END
$$;
