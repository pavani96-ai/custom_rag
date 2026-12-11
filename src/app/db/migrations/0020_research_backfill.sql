-- A collection that already holds QueryMesh papers is a research collection (owner, 2026-12-11).
-- Migration 0018 turned the flag off everywhere, which switched QueryMesh off for the arXiv
-- collections it had been filling. Collections with no registry rows stay off.

UPDATE collections SET research = TRUE
WHERE id IN (SELECT DISTINCT collection_id FROM agents.papers WHERE collection_id IS NOT NULL);
