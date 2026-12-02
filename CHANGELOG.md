# Changelog

Read at the start of every session. Each date has about 10 short lines, covering only what affects future work. Move old entries to [ARCHIVE.md](ARCHIVE.md).

## 2026-12-02

- Dependency: `onnxruntime==1.20.1` is pinned in `src/requirements.txt`. Scanned PDFs need it for RapidOCR. Without it, indexing failed with "onnxruntime is not installed".
- Ops: a Docker Desktop bind-mount problem can leave `data/storage` unwritable for API or worker. Recreate those containers with `--force-recreate` after recreating the folder.
- Ops memory: `ops/compose.yaml` caps api 1g, worker 3g, opensearch 2g. The worker runs 2 Celery children and replaces each after 1.5 GB. WSL's total RAM comes from Windows `.wslconfig`, not from compose.
- Ops models: the worker mounts the `hf-cache` volume at `/home/app/.cache/huggingface`, so Docling and OCR models survive container recreation. The first scanned-PDF run after a new volume still downloads them. The API image makes that path app-owned, so the volume is writable.
- Document AI (`rag/providers/document_ai.py`): a PDF that Docling reads no text from goes to Document OCR when `DOCUMENT_AI_PROCESSOR_ID` is set. Empty means off. Needs `GOOGLE_CLOUD_PROJECT`, `DOCUMENT_AI_LOCATION`, and `DOCUMENT_AI_CREDENTIALS_FILE` (mounted read-only at `/secrets/gcp-credentials.json`). Billed per page. Not yet run against the live service.
- Files with no text fail with `NO_TEXT_MESSAGE`. They are never marked ready with zero chunks.
- Retry: `POST /collections/{id}/documents/{doc}/retry` re-queues a failed document, or a ready one with no chunks, so it goes through Document AI. Returns 409 when the document has chunks, is already in progress, or its bytes are already indexed.
- Chat (`/chat/stream`) tries the table route first, like `/ask`, then falls back to documents. The table turn opens its conversation before streaming, because the request connection closes after the route returns.
- Router prompt: several numbers from one table are one `table` question, not `parallel`.
- Table instruction: the model replies `NOT_FOUND` when a column or record is missing. That returns no table answer, so the document path answers.
- Temporary exception (CLAUDE.md): pandas code runs with no time limit off the main thread (`rag/structured/query.py`). Replace before production.
- `GET /workspaces/{id}/collections` lists a workspace's collections for any member. The web home page does not show the list yet.
- `question_routed` and `structured_query` logs include the question text. Treat API logs as sensitive.
- Manual step: `rag_readonly` needs `LOGIN` and a password (`ALTER ROLE`). Migration 0007 does not set it. Its password must match `RAG_READONLY_PASSWORD`.
- Not verified: web typecheck and build, and the chat UI after the latest rebuild.
- Open: CSV indexing is slow (518 chunks took 698 s), and the Jina rate-limit cause is unconfirmed. The medical JSON must be a top-level array. CSV re-uploads wait until the worker is started again.

## 2026-11-30

- Question router (`rag/routing/classifier.py`): one Gemini structured call (`GEMINI_ROUTER_MODEL`) returns `documents`, `table`, `parallel`, or `multistep`. Parallel and multistep carry up to 4 ordered sub-questions, each with its own source. A single usable part collapses to that source's route. Any failure falls back to documents.
- Parallel parts run on their own DB connections; multistep parts run in order, each seeing the previous answer (1000-char cap). One synthesis call combines the parts (`rag/routing/composed.py`). A failed part is marked unanswered; a failed synthesis joins the parts.
- `/ask` goes through `api/question_router.py`. Collections with no tables skip the router call.
- Not verified: browser run of `/ask` against real providers, a real Postgres run of table ingest and the read-only role, and the `rag_readonly` login setup.
- Next: evaluation dataset and Ragas evaluation.

## 2026-11-27

- Chat memory: `ChatSummaryMemoryBuffer` with `PostgresChatStore` (`rag/memory/memory.py`, migration `0005`). The `messages` table is the source of truth; memory failures never fail a turn. Redis is for a future semantic cache only.
- Unverified: the chat-store SQL against real PostgreSQL, and migration `0005` on a real database.
- Retrieval: BM25 keyword branch (`rag/ingestion/keyword.py`) merged with vector search at 0.6 / 0.4. Weights are untuned. Next: tune on the milestone 1 frozen cases.
- Answers are plain text (`PLAIN_TEXT_RULE`); the chat UI does not render markdown or math.
- Chunk index is `chunks_jina_v5_512_v2`. A dimension or layout change needs a new index name. Demo collections need re-ingest.
- Uploads: any type in `ALLOWED_EXTENSIONS`. Only PDFs open inline; other types download. Images, audio, and video are rejected (no OCR yet). Limits: 50 MB per file, 100 MB per request (over-limit gets 413 and stores nothing), 50 files per ingest.
- Duplicate guard: SHA-256 per collection. Re-uploading the same bytes returns `duplicate` and adds no chunks. Migration `0006` must not be applied until the dev DB has no duplicate unfailed rows.
- Pins: `google-genai` must stay below 3 for LlamaIndex Gemini.
- Milestone 2 is paused: auth and Google token checks exist. Not done: `GET /me`, web sign-in, real-account test. Workspace ID comes from `NEXT_PUBLIC_WORKSPACE_ID` until login.
- Open: scanned PDFs are untested (OCR is milestone 3); `/ask` summaries use top-k passages only.
- Not pushed: `feature/milestone-1-scaffold-and-db` needs `git push`. The refactor is uncommitted.
