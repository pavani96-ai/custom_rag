-- A paper whose RAG document was deleted (owner, 2026-12-11). The agents reconcile the registry
-- against the collection's real document list before they decide what is held: a row whose
-- document is gone becomes `deleted`, so it no longer counts toward the cap and the paper can be
-- queued again.

ALTER TABLE agents.papers DROP CONSTRAINT papers_status_check;
ALTER TABLE agents.papers ADD CONSTRAINT papers_status_check CHECK (
    status IN (
        'queued', 'ingesting', 'ingested', 'duplicate', 'failed', 'timeout', 'superseded', 'deleted'
    )
);
