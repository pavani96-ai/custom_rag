-- Moving a collection to another embedding model (owner, 2026-12-11). collections.embedding_profile
-- (0001) names the profile the collection is searched with ('default' = the configured model).
-- migration_target is the profile being built; the old one keeps answering until the switch.
ALTER TABLE collections
    ADD COLUMN migration_target TEXT,
    ADD COLUMN migration_status TEXT CHECK (migration_status IN ('running', 'failed')),
    ADD COLUMN migration_done INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN migration_total INTEGER NOT NULL DEFAULT 0;
