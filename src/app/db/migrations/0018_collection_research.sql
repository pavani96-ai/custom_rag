-- A collection is a research collection only when its owner says so (owner, 2026-12-11).
-- QueryMesh answers over, and adds arXiv papers to, research collections only: a personal
-- collection must never get papers added to it. Every existing collection starts as not research.

ALTER TABLE collections ADD COLUMN research BOOLEAN NOT NULL DEFAULT FALSE;
