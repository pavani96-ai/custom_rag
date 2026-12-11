-- A paper is one row per (arxiv_id, version, collection) (owner, 2026-12-11). Before, the key
-- was (arxiv_id, version) alone, so a paper ingested into one collection counted as already held
-- for every other collection and was never added there. Every existing row keeps its collection,
-- so the wider key cannot clash.

ALTER TABLE agents.papers DROP CONSTRAINT papers_arxiv_id_version_key;
ALTER TABLE agents.papers ADD CONSTRAINT papers_arxiv_id_version_collection_key
    UNIQUE (arxiv_id, version, collection_id);
