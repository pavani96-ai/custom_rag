-- Background ingestion for QueryMesh (owner, 2026-12-10): a question that needs papers the
-- collection lacks queues them here and answers at once; a Celery beat task ingests the queue.
--
-- Two new states: `queued` (waiting) and `ingesting` (claimed by the ingest task; one claimed
-- longer ago than the stale limit is taken again). `source` says who asked for the paper (the
-- daily fetch or a question), which the per-day limit on question-queued papers counts. `paper`
-- keeps the arXiv metadata the ingest task needs, so the queue is this table and nothing else.

ALTER TABLE agents.papers DROP CONSTRAINT papers_status_check;
ALTER TABLE agents.papers ADD CONSTRAINT papers_status_check CHECK (
    status IN ('queued', 'ingesting', 'ingested', 'duplicate', 'failed', 'timeout', 'superseded')
);
ALTER TABLE agents.papers
    ADD COLUMN source TEXT NOT NULL DEFAULT 'daily' CHECK (source IN ('daily', 'question')),
    ADD COLUMN paper JSONB;
