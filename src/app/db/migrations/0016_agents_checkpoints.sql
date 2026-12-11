-- QueryMesh run-state checkpoints (owner, 2026-12-09: a Postgres checkpointer for the agents).
--
-- LangGraph's saver creates its own tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`,
-- `checkpoint_migrations`) with `setup()` when the gateway starts, on a connection with the
-- normal login and the search path `agents`. This migration makes every table created there
-- usable by agents_rw, the role the saver then runs as, and gives it DELETE so the scheduler can
-- remove runs past AGENT_CHECKPOINT_TTL_DAYS. agents.papers keeps its narrower grant (0014).
ALTER DEFAULT PRIVILEGES IN SCHEMA agents
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO agents_rw;
