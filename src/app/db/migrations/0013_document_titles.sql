-- Document title for search filters and answers (owner's decision, 2026-12-08).
--
-- title is written at ingest by LlamaIndex TitleExtractor (small model) for text documents and is
-- the file name for table files. title_identity hashes the first chunks the title was read from,
-- the model, and the title prompt version, so a reindex with the same text makes no model call.

ALTER TABLE documents ADD COLUMN title TEXT;
ALTER TABLE documents ADD COLUMN title_identity TEXT;
