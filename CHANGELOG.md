# Changelog

Read at the start of every session. Each date has about 10 short lines, covering only what affects future work. Move old entries to [ARCHIVE.md](ARCHIVE.md).

## 2026-11-27

- Chat memory: LlamaIndex `ChatSummaryMemoryBuffer` with `PostgresChatStore` (`rag/memory/memory.py`, migration `0005`). The `messages` table stays the source of truth. Memory failures never fail a turn.
- Unverified: the chat-store SQL against real PostgreSQL, migration 0005 on a real database, and the Docker `make check` run.
- Retrieval: BM25 keyword branch (`rag/ingestion/keyword.py`) merged with vector search by weights (0.6 / 0.4). Weights are untuned. Next: tune on the milestone 1 frozen cases, then run the live search check.
- Answers are plain text (`PLAIN_TEXT_RULE`); the chat UI does not render markdown or math.
- Milestone 2 is paused and uncommitted. Auth and Google token checks exist. Not done: `GET /me`, web sign-in, real-account test.
- Redis is for a future semantic cache only. PostgreSQL holds chat history.
- Chunk index is `chunks_jina_v5_512_v2`. A dimension or layout change needs a new index name. Demo collections need re-ingest.
- Uploads accept every type in `ALLOWED_EXTENSIONS` (default: pdf, docx, pptx, xlsx, xls, csv, txt, md, epub, json, html). IPYNB is dropped (no `nbconvert`). DOCX needs `docx2txt`, EPUB needs `EbookLib` and `html2text`; all three are pinned in `requirements.txt`. Originals are stored with their extension. Reading uses `SimpleDirectoryReader` through a temp file deleted after each read (its in-memory `fs` path failed in this version). Only PDFs open inline in the viewer; other types download. Images, audio, and video are not accepted (no OCR yet). Docling is removed for now. Duplicate guard: ingest checks the SHA-256 per collection (unfailed documents only) and returns `duplicate` without queuing, so re-uploading the same bytes adds no chunks. Migration `0006` adds a unique partial index on `(collection_id, content_hash)` for unfailed documents; a racing insert returns the winner as `duplicate`. The response names the existing file, not the new name. Apply `0006` only after checking the dev DB has no duplicate unfailed rows.
- Upload limits: 50 MB per file (`MAX_UPLOAD_BYTES`), 100 MB total per upload request (`MAX_BATCH_BYTES`). An over-limit request gets 413 and stores nothing. 50 files per ingest request (`MAX_BATCH_FILES`).
- Docker: `make up` removes replaced images, stopped containers, and build cache older than 7 days (`prune-old`).
- Pins: `google-genai` must stay below 3 for LlamaIndex Gemini.
- Open: PDF only (scans untested, OCR in milestone 3); `/ask` summaries use top-k passages only; workspace ID comes from `NEXT_PUBLIC_WORKSPACE_ID` until login.
- Not pushed: `feature/milestone-1-scaffold-and-db` needs `git push`. The refactor is uncommitted.
