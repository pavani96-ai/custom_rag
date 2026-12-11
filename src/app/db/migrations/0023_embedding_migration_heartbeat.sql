-- A rebuild that stops moving (the worker was killed) must not hold a collection forever
-- (owner, 2026-12-11). The worker stamps this on every batch; a rebuild whose stamp is older than
-- EMBEDDING_MIGRATION_STALE_S counts as failed and can be started again, resuming where it left off.
ALTER TABLE collections ADD COLUMN migration_updated_at TIMESTAMPTZ;
