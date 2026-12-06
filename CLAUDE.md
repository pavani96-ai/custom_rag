# Project instructions

Private document workspace: ingests documents, answers with verified citations, and runs exact calculations over structured data. Stack: Next.js, FastAPI, Celery, LlamaIndex, PostgreSQL, OpenSearch, Redis, Cloud Storage, Vertex AI, Document AI, Docker Compose locally, GKE and Terraform in the cloud.

## Read first

- [docs/architecture.md](docs/architecture.md): boundaries, API contracts, cache identities, and the invariants. Read it before changing routes, retrieval, citations, or ingestion.
- [docs/plan.md](docs/plan.md): milestone order and acceptance checks.
- [CHANGELOG.md](CHANGELOG.md): decisions, dependencies, and open items. Read at session start.
- [ARCHIVE.md](ARCHIVE.md): older history. Read only when a task needs earlier context.

At the end of each session, add a dated entry to CHANGELOG.md. Move entries that no longer affect future work to ARCHIVE.md.

## Workflow

- Pass a milestone's acceptance checks before reporting it done; keep its checkboxes unchecked until then.
- Extend earlier interfaces rather than replacing them.
- When a design decision changes, update the relevant doc in the same change.
- Report verification gaps and blockers first.

## Layout

- `apps/web/`: Next.js UI
- `src/app/api/`: FastAPI app (`main.py`) and all HTTP routes (`routes.py`)
- `src/app/rag/`: extraction, chunking, indexing, OpenSearch chunk index (`vectorstore.py`); `rag/providers/embedder.py` holds the Jina embedding client
- `src/app/config/`: settings from environment and `.env`; `src/app/workers/`: Celery app and tasks (`tasks.py`)
- `src/app/schema/models.py`: every Pydantic request, response, and provider payload model
- `src/app/db/`: migration runner, SQL migrations (`db/migrations/`), and conversation queries (`conversations.py`); original-file storage in `src/app/rag/storage/document_storage.py`; `src/app/observability/`: JSON logs
- `src/tests/`, `ops/api.Dockerfile`: API image (build context is `src/`)
- `evals/`, `ops/`, `infra/terraform/`

## Commands

- `make env`: create `.env` from `.env.example` (then fill in the placeholders)
- `make up` / `make down` / `make logs`: local stack via Compose (API on 127.0.0.1:8000, Flower on 127.0.0.1:5555)
- `make check`: lint and tests for the API, and typecheck and build for the web, all in Docker

## Conventions

- SQL is backend-generated, parameterized, and read-only, except table-question SQL below.
- Table questions run model-written SQL directly on PostgreSQL (project owner's decision, 2026-12-05; this is the design, not a temporary exception). Every query must pass the guard (`src/app/rag/structured/sql_guard.py`): one SELECT (or UNION/INTERSECT/EXCEPT of SELECTs), only the tables chosen for that question (short names rewritten to `ds` tables), only allowlisted functions, and earlier step values as bound parameters. It runs through `rag_readonly` inside `collection_session` (`access.py`): a read-only transaction under the collection's role `rag_c_<collection hex>`, with `TABLE_SQL_TIMEOUT_MS` and a `work_mem` cap, reading at most `MAX_RESULT_ROWS + 1` rows. `rag_readonly` has no SELECT on `ds` by itself (migration 0008), so a query naming another collection's table is refused by PostgreSQL too. Nested cells are flattened into child tables at ingest (`flatten.py`, `load.py`). Never give `rag_readonly` direct grants on `ds`, and never add a function to the guard's allowlist that runs SQL text or changes settings or roles.
- Chat turns and `/ask` both use the router: table, parallel, and multistep routes, with documents as the fallback. A failed table part falls back to documents. Chat returns composed answers without passage citations.
- Routing: the router (`rag/routing/classifier.py`) picks one route: `hybrid`, `sql`, `summary`, or `multistep` (2026-12-04: `graph`, `mixed`, and the `decompose` flag were removed; 2026-12-06: the graph is a third retrieval branch and the source of summary global search, not a route; see docs/architecture.md). `/ask` returns the route that answered in `route`. `sql` answers from one table with the computed value (one model call). `summary` summarizes one named document (`rag/routing/summary.py`), with exact table facts when it has tables; it is kept only when the same router call says the user wants a whole document summarized, otherwise the question uses `hybrid`. `multistep` (several parts, or one part needs another's answer, from any sources) runs plan-and-execute: the planner (`rag/routing/planner.py`) writes checked sub-questions with sources and dependencies; the executor (`rag/routing/executor.py`) runs independent steps at the same time, blocks steps whose dependency failed, and binds earlier values as SQL parameters in table steps. A table step can join several tables (`join_tables`). `hybrid` uses document search. In chat, the final call of `summary` and `multistep` answers streams. Every question (2026-12-05: first questions too, owner's decision) is first rewritten to stand on its own and be specific (`rag/routing/rewriter.py`, small model), with earlier turns and the collection's catalog of table columns and document names; vague questions become specific ones. The router's table criteria list each table's file and columns.
- Every model call is logged as `llm_usage` with stage, tokens, and cost (`observability/llm_usage.py`); wrap new model calls in `llm_stage(...)`, and use `chat` with a JSON schema rather than Gemini `structured_predict`, which emits no usage event.
- Printed scans: Docling with RapidOCR. Marked handwriting: Document AI.
- Keep operational IDs and upload time out of model and embedding text.
- Count provider calls in tests to verify cache reuse.

## Do not

- Commit `.env` files, credentials, or Secret Manager values.
- Add provider calls that bypass leases and cache identities.
- Expand scope beyond the requested milestone without asking.
