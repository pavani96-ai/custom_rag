# Private Document Workspace — production-grade RAG

Upload PDFs, Word files, slides, scans, spreadsheets, and JSON into a private collection, then ask questions in a chat. Answers from documents cite the exact passages and pages they used. Answers from tables are **computed with SQL**, not guessed by the model. Questions that need both are planned and run as several steps.

> **Status:** runs end to end locally with Docker Compose (web UI, API, workers, search, graph, metrics). Cloud deployment (Terraform and GKE) is designed but not built yet. See [Project status](#project-status).

---

## Contents

1. [What it does](#what-it-does)
2. [Engineering highlights](#engineering-highlights)
3. [Architecture](#architecture)
4. [How a question is answered](#how-a-question-is-answered)
5. [How a document is ingested](#how-a-document-is-ingested)
6. [Security and safety](#security-and-safety)
7. [Observability and evaluation](#observability-and-evaluation)
8. [Tech stack](#tech-stack)
9. [Quick start](#quick-start)
10. [Using the app](#using-the-app)
11. [API reference](#api-reference)
12. [Development](#development)
13. [Configuration](#configuration)
14. [Troubleshooting](#troubleshooting)
15. [Project status](#project-status)
16. [Further reading](#further-reading)

---

## What it does

| You ask | The system |
|---|---|
| "What does the guide say about late deposits?" | Searches the documents (vector + keyword + optional knowledge graph), reranks, and answers **only** from those passages, with numbered citations that open the source page. |
| "What was total revenue by region in 2025?" | Picks the right table, has the model write one SQL `SELECT`, checks it with a SQL guard, runs it read-only on PostgreSQL, and returns the computed value. |
| "Summarize the RAG paper." | Reads **every** chunk of that document in order and summarizes it with LlamaIndex `tree_summarize`. A plain summary is stored and reused. |
| "Which customer spent the most, and what does the policy say about their tier?" | Plans sub-questions, runs independent ones in parallel, passes earlier results into later SQL as bound parameters, then writes one answer. |
| A follow-up such as "And in 2024?" | Rewrites it into a standalone question from the conversation first. |
| "What's the weather in Paris?" | Refuses: it never answers from general knowledge. |

Supported files: PDF, DOCX, PPTX, HTML, EPUB, Markdown, TXT, PNG/JPEG (OCR), and CSV, XLSX, XLS, JSON (as tables).

---

## Engineering highlights

The points worth asking about in an interview:

- **Routing rather than one pipeline.** One typed router call (TypeSafe) picks one of five routes per question: `hybrid`, `sql`, `summary`, `multistep`, or `broad`. Each route uses the right tool: retrieval for text, SQL for numbers, whole-document reading for summaries.
- **Numbers come from SQL, never from retrieved text.** Spreadsheets become typed PostgreSQL tables. Search indexes only a small "table card" per sheet (columns, value lists, sample rows), so search finds *which* table and SQL computes the answer. On a 5,576-row CSV this cut ingest from about 30 min of embedding (1,762 row chunks) to 48 chunks in 5.5 s.
- **Model-written SQL, made safe in layers.**
  1. A `sqlglot` guard allows only one `SELECT`, the chosen tables, and allowlisted functions.
  2. Earlier step values are bound parameters, never string concatenation.
  3. Each collection has its own PostgreSQL role, and the query runs read-only with a time limit, a `work_mem` cap, and a row cap.
  4. Even if the guard missed something, PostgreSQL itself refuses another collection's table.
- **Plan-and-execute.** A planner writes checked sub-questions with dependencies. The executor runs them in waves, in parallel, and blocks any step whose dependency failed, so a failure is never passed along as an answer.
- **Hybrid retrieval and verified citations.**
  - Retrieval: k-NN and BM25 run in parallel on OpenSearch (plus an optional Neo4j graph branch), with weighted rank fusion (RRF), a Jina reranker, and neighbor-chunk expansion.
  - Citations: every `[n]` the model writes is checked against the passages it was given before it reaches the user.
- **Failures are visible.** A failed table query, plan, or summary returns a clear 502 or chat error. It never silently falls back to a wrong document answer.
- **Prompt-injection defense.** NeMo Guardrails runs three rails:
  - a question rail, on every question;
  - an answer rail, on `/ask` answers;
  - a document rail at ingest, which flags instruction-like chunks so they are wrapped as untrusted or excluded.

  A deterministic leak check blocks internal table names, roles, and keys from answers.
- **Cost and latency.**
  - Every model call is logged once with stage, tokens, and USD cost.
  - Prompts put repeated content first so Gemini's prompt cache applies.
  - Each stage has its own model, thinking level, and timeout.
  - First questions skip the rewrite call.
  - Generic summaries are cached under a content hash.
- **Measured, not assumed.** Labeled eval sets check route accuracy, exact values, and abstention. Ragas, a golden-SQL eval (does the SQL return the right rows?), and an LLM judge whose flags are checked by hand. Design decisions in [CHANGELOG.md](CHANGELOG.md) cite the measurement behind them.
- **Production habits.**
  - Idempotent ingest: duplicate uploads are detected by SHA-256.
  - The job and its outbox row are written in one transaction.
  - JSON logs with request and job IDs.
  - Prometheus and Grafana metrics, and Langfuse traces.
  - Strict typing, mocked tests for every feature, and everything checked in Docker.

---

## Architecture

```mermaid
flowchart LR
    subgraph Client
        WEB["Next.js web app<br/>upload · chat · citations"]
        MCP["MCP server<br/>Claude Code / Desktop"]
        CURL["curl / scripts"]
    end

    subgraph API["FastAPI (src/app/api)"]
        ROUTES["routes.py<br/>auth · uploads · ask · chat SSE"]
        GUARD_IN["NeMo question rail"]
        REWRITE["Follow-up rewriter"]
        ROUTER["Router (TypeSafe)"]
        HYB["hybrid<br/>search + rerank + cited answer"]
        SQL["sql<br/>guarded model-written SQL"]
        SUM["summary<br/>SummaryIndex tree_summarize"]
        MULTI["multistep<br/>planner + parallel executor"]
        BROAD["broad (trial)<br/>graph community reports"]
    end

    subgraph Workers["Celery workers (src/app/workers)"]
        INGEST["parse (Docling / Document AI OCR)<br/>chunk · injection scan · embed"]
        TABLES["typed tables + table cards"]
        GRAPHB["graph build (optional)"]
    end

    subgraph Data
        PG[("PostgreSQL<br/>metadata · chats · ds.* tables")]
        OS[("OpenSearch<br/>chunks · vectors · BM25")]
        NEO[("Neo4j<br/>knowledge graph")]
        REDIS[("Redis<br/>Celery broker")]
        FILES[("Local folder / Cloud Storage<br/>originals")]
    end

    subgraph Providers
        GEM["Gemini<br/>(AI Studio or Vertex AI)"]
        JINA["Jina<br/>embeddings + reranker"]
        DAI["Document AI<br/>OCR"]
    end

    WEB & MCP & CURL --> ROUTES
    ROUTES --> GUARD_IN --> REWRITE --> ROUTER
    ROUTER --> HYB & SQL & SUM & MULTI & BROAD
    MULTI --> HYB & SQL
    ROUTES -- "store original, job + outbox" --> PG & FILES
    ROUTES -- queue --> REDIS --> INGEST
    INGEST --> TABLES --> PG
    INGEST --> OS
    INGEST --> GRAPHB --> NEO
    INGEST --> DAI
    INGEST --> JINA
    HYB --> OS & NEO & JINA & GEM
    SQL --> PG
    SQL & SUM & MULTI & BROAD --> GEM
```

Three flows, one line each:

- **Ingest:** upload → original stored → job and outbox row written in one transaction → Celery worker parses, chunks, scans, embeds → OpenSearch (text) or PostgreSQL (tables) → document `ready`.
- **Query:** question → guard rail → (follow-up rewrite) → router → one route → answer with citations or a computed value → answer rail and leak check.
- **Evaluate:** offline scripts call the running API with labeled questions and score routes, values, SQL results, and faithfulness.

| Component | Role |
|---|---|
| **Next.js** (`apps/web`) | Collection setup and multi-file upload with per-file status. Streaming chat with clickable citations that open the cited PDF page, a documents panel with reindex, and Markdown export. |
| **FastAPI** (`src/app/api`) | Auth and authorization, uploads, ingest jobs, search, `/ask`, chat over server-sent events, conversations, source files. |
| **Celery + Redis** | Background ingestion (parse, OCR, embed, index, graph). Flower dashboard. |
| **LlamaIndex** | Nodes and links, vector store wrapper, reranking, `SummaryIndex`, `PropertyGraphIndex`, Gemini client, chat memory. |
| **PostgreSQL** | Workspaces, collections, documents, jobs, outbox, conversations and memory, typed dataset tables (`ds.*`), stored summaries. |
| **OpenSearch** | Chunk text, 512-dim Jina vectors (exact k-NN), BM25 keyword index. |
| **Neo4j** | Knowledge graph only (entities, relations, chunk links, communities). Chunks stay in OpenSearch. |
| **Gemini** | Answers, SQL writing, planning, summaries, guard rails. Small model for rewrites, memory, and graph extraction. |
| **Jina** | `jina-embeddings-v5-text-small` embeddings and `jina-reranker-v3.5`. |
| **Document AI** | The only OCR engine: scanned PDFs, images, handwriting. |
| **Prometheus, Grafana, Langfuse** | Metrics dashboards and LLM traces. |

---

## How a question is answered

```mermaid
flowchart TD
    Q["Question (+ conversation)"] --> G{"NeMo question rail"}
    G -- blocked --> R0["Fixed refusal"]
    G -- ok --> RW{"Has earlier turns?"}
    RW -- yes --> RWC["Rewrite to standalone<br/>(small model)"] --> RT
    RW -- no --> RT["Router: one typed call<br/>route + table + document"]
    RT -->|hybrid / multihop| H["Vector + BM25 (+ graph)<br/>→ fuse → Jina rerank → neighbors<br/>→ Gemini cited answer"]
    RT -->|sql| S["Table SQL → guard → read-only<br/>collection role → computed value"]
    RT -->|summary| SU{"Generic summary?"}
    SU -- yes --> SC["Stored summary<br/>(written on first ask)"]
    SU -- no --> ST["tree_summarize over<br/>every chunk"]
    RT -->|multistep| M["Planner → steps in parallel waves<br/>(table / document) → synthesis"]
    RT -->|broad, trial| B["Community reports<br/>map → reduce"]
    H & S & SC & ST & M & B --> OUT["Citation check · answer rail · leak check"]
```

| Route | Chosen when | What runs |
|---|---|---|
| `hybrid` | A fact from document text | Parallel k-NN + BM25 (+ graph branch) → weighted fusion → Jina rerank → up to 20 passages + neighbors → Gemini answer with validated `[n]` citations. Also the fallback for an unknown route. |
| `hybrid` + `multihop` | Links facts from two places in the documents | Same, with a higher graph weight and more graph candidates. |
| `sql` | Look up, filter, count, or calculate over one table | One model call writes a PostgreSQL `SELECT`. The guard checks it, and it runs under the collection's read-only role. The answer is the computed value. |
| `summary` | Summarize one whole text document | Stored generic summary, or `SummaryIndex` + `tree_summarize` over every chunk for a focused question. Table files are never summarized. |
| `multistep` | Several parts, or one part needs another's answer, and at least one needs a table | Plan → validate → run steps in parallel waves → bind values as SQL parameters → one final answer that names any part not found. |
| `broad` (trial, off by default) | Themes across the whole collection | Graph community reports, map and reduce. Falls back to `hybrid` if nothing matches. |

In chat, answers stream token by token. Multistep answers also send progress notes such as "Planning the steps" and "Step 2 of 3 done".

---

## How a document is ingested

1. **Upload** (`POST /collections/{id}/uploads`). The API checks type and size, computes SHA-256, and stores the original. If the collection already has an unfailed document with the same hash, it returns `duplicate` and queues nothing.
2. **Queue** (`POST .../documents/ingest`). The document, its job, and an outbox row are written in one transaction, and the job goes to Celery through Redis. Status moves `queued` → `processing` → `ready` or `failed`.
3. **Text documents.**
   - Parse: Docling (OCR off, table structure on, tables kept as Markdown with headers). A PDF or image with no text layer goes to Google Document AI.
   - Chunk: chunk IDs are deterministic, made from the document, location, and a text hash.
   - Scan: the injection scanner checks each chunk.
   - Embed and index: Jina embeddings, then a bulk write to OpenSearch.
   - Graph (optional, `GRAPH_ENABLED`): a Celery task extracts entities into Neo4j.
4. **Table files.** Each sheet becomes a typed table `ds.d_<uuid>`. Nested list or record cells become child tables. The table is granted only to that collection's role, and one table card per sheet is indexed for search.
5. Only `ready` documents are searched. Reingest clears the old chunks first, so nothing goes stale.

---

## Security and safety

- **Tenant isolation.** Every collection route calls `authorize_collection`. An unknown collection and someone else's collection both return 404, so IDs cannot be probed. Table SQL runs under a per-collection PostgreSQL role.
- **Authentication.** The API verifies a Google ID token (`Authorization: Bearer …`). Locally, with `ALLOW_DEV_USER=true` and outside cloud mode, requests without a token act as a seeded dev user.
- **SQL safety.** See [Engineering highlights](#engineering-highlights). `rag_readonly` has no direct grants on `ds`, and the guard never allows functions that run SQL text or change settings.
- **Untrusted content.** Retrieved passages, table cells, and the user's question go into prompts as marked data. Chunks flagged at ingest are wrapped as untrusted, or excluded with `GUARDRAILS_DOC_ACTION=exclude`.
- **Secrets.** Read only from the environment through `src/app/config/settings.py`. Never logged, never in traces.
- **Uploads via MCP.** These are limited to `MCP_UPLOAD_DIR`, so the model cannot read `.env` or key files.

---

## Observability and evaluation

| Tool | What you get | Where |
|---|---|---|
| JSON logs (structlog) | One line per event with `request_id`, `job_id`, `conversation_id`. `llm_usage` per model call: stage, tokens, cost. | `make logs` |
| Prometheus + Grafana | Request rate, 5xx ratio, latency by route and stage, first-token time, routes chosen, queue depth, documents by status, tokens and cost. | http://127.0.0.1:3001 → folder **RAG** → **RAG overview** |
| Flower | Celery workers, tasks, retries | http://127.0.0.1:5555 |
| Langfuse (opt-in) | One trace per `/ask`, `/search`, chat turn, and indexing job, with each stage, prompt, SQL, and passage. | Set `LANGFUSE_TRACING_ENABLED=true` and keys |

Evaluation (calls paid APIs; the stack must be running and the data ingested):

| Command | Measures |
|---|---|
| `make eval-run` | Labeled questions (`evals/v2`, `evals/v3`): route accuracy, expected values, abstention, plus Ragas faithfulness, relevancy, and recall. |
| `make eval-sql` | Golden SQL: does the SQL the workflow ran return the same rows as a reference query? |
| `make eval-v4-run` | Larger set (novel, finance, scans) with an LLM judge, time to first token, and token and cost report. `make eval-v4-compare` diffs two runs. |

---

## Tech stack

| Layer | Tools |
|---|---|
| Frontend | Next.js 15, React 19, TypeScript |
| Backend | Python 3.12, FastAPI, Pydantic, Celery, psycopg 3 |
| RAG framework | LlamaIndex 0.14 (core, Docling reader, OpenSearch, Neo4j, Google GenAI, Jina rerank) |
| Models | Gemini (`gemini-3.5-flash`, `gemini-3.5-flash-lite`), Jina embeddings and reranker, TypeSafe router |
| Parsing | Docling, Google Document AI |
| Storage | PostgreSQL 16, OpenSearch 2.18, Neo4j 5, Redis 7 |
| Safety | sqlglot SQL guard, NeMo Guardrails 0.25 |
| Ops | Docker Compose, Prometheus, Grafana, Flower, OpenTelemetry, Langfuse |
| Evaluation | Ragas, custom deterministic checks, LLM judge |
| Integrations | MCP server (official `mcp` SDK) |

---

## Quick start

### Prerequisites

- Docker and Docker Compose
- API keys: **Jina** and **Gemini** (Google AI Studio), or a Google Cloud project for Vertex AI
- Optional: a **TypeSafe** key for the router (without it every question uses `hybrid`), and a Document AI processor for OCR
- On Linux or WSL, OpenSearch needs:

```bash
sudo sysctl -w vm.max_map_count=262144
```

### 1. Create `.env`

```bash
make env
```

Expected: `.env` is created from `.env.example`. Open it and set at least:

| Variable | Purpose |
|---|---|
| `POSTGRES_PASSWORD` | App database password (any value) |
| `RAG_READONLY_PASSWORD` | Password for the read-only role that runs table SQL. No URL-special characters such as `@`. |
| `JINA_API_KEY` | Embeddings and reranking |
| `GEMINI_API_KEY` | Gemini. Or set `GEMINI_VERTEX=true` and `GOOGLE_CLOUD_PROJECT`. |
| `TYPESAFE_API_KEY` | Question router (optional; empty means all questions go to `hybrid`) |
| `NEO4J_PASSWORD` | Graph database password |
| `GRAFANA_ADMIN_PASSWORD` | Grafana login |
| `DOCUMENT_AI_PROCESSOR_ID`, `DOCUMENT_AI_CREDENTIALS_FILE` | Optional: OCR for scans and images |

Never commit `.env`.

### 2. Start the stack

```bash
make up
```

Expected: the images build, all services start, and pending database migrations are applied.

### 3. Enable the read-only SQL login (one time)

The migration creates `rag_readonly` without a login. Give it the password from `.env`:

```bash
docker compose --env-file .env -f ops/compose.yaml exec postgres \
  psql -U rag -d rag -c "ALTER ROLE rag_readonly LOGIN PASSWORD '<your RAG_READONLY_PASSWORD>';"
```

Expected: `ALTER ROLE`. Without this step, table questions fail.

### 4. Check it is up

```bash
curl http://127.0.0.1:8000/health
```

Expected: JSON with `"status": "ok"`.

| Service | Address |
|---|---|
| Web app | http://127.0.0.1:3000 |
| API (interactive docs at `/docs`) | http://127.0.0.1:8000 |
| Flower | http://127.0.0.1:5555 |
| Grafana | http://127.0.0.1:3001 (user `admin`) |
| Prometheus | http://127.0.0.1:9090 |
| Neo4j browser | http://127.0.0.1:7474 |
| PostgreSQL | `127.0.0.1:5432`, database and user `rag` |
| Redis | `127.0.0.1:6379` |

---

## Using the app

### In the browser

1. Open http://127.0.0.1:3000, create a collection, and choose files. Each file shows its own status as it is stored and indexed.
2. Click **Open chat**. Ask a question. The answer streams, and each citation number opens the cited passage. **Open page** opens that page of the original PDF.
3. The **Documents** panel shows each file's status and can reindex it. Conversations are saved and can be exported as Markdown.

Try the sample files in [docs/demo-docs/](docs/demo-docs/): PDFs, a PPTX, a scanned PDF, a CSV, an XLSX, and a JSON file.

### From the command line

```bash
# 1. Ingest a file into the demo collection and wait until it is ready
make demo-ingest PDF="docs/demo-docs/8-15 Activation functions.pdf"

# 2. Ask a question (routed, cited)
make demo-ask QUERY="What is an activation function?" TOP_K=5

# 3. Search only, no answer
make demo-search QUERY="activation functions"

# 4. Check one document
make document-status DOCUMENT_ID=<document UUID>
```

Expected:
1. The ingest output ends with `<file> is ready`.
2. The ask response has `answer`, `route`, and `sources` (document, page, passage).
3. The search response is a ranked list of passages.
4. The status query prints `queued`, `processing`, `ready`, or `failed`.

Use another collection with `COLLECTION_ID=<uuid>`.

### With curl

```bash
curl -s -X POST "http://127.0.0.1:8000/collections/$COLLECTION_ID/ask?include_sql=true" \
  -H 'Content-Type: application/json' \
  -d '{"query": "What is the average order value by region?"}'
```

`include_sql=true` also returns the SQL that ran and its rows. Pass `"history": [...]` or `"conversation_id": "..."` to ask a follow-up.

### From Claude Code or Claude Desktop (MCP)

```bash
make mcp-install
```

Expected: a `.venv-mcp` environment is created. Claude Code then starts the server from [.mcp.json](.mcp.json). It offers these tools: `list_collections`, `list_documents`, `search`, `ask`, `get_job`, `ingest_file`, `retry_document`, and `reingest_document`. Set `MCP_UPLOAD_DIR` to allow `ingest_file`.

---

## API reference

All routes check collection access. Full contracts are in [docs/architecture.md](docs/architecture.md#upload-and-indexing-api).

| Method and path | Purpose |
|---|---|
| `POST /workspaces/{id}/collections` · `GET` | Create or list collections |
| `POST /collections/{id}/uploads` | Store originals (validates type, size, hash) |
| `POST /collections/{id}/documents/ingest` | Queue indexing → 202 with job IDs |
| `GET /collections/{id}/documents` | Documents with status and errors |
| `POST /collections/{id}/documents/{doc}/retry` · `/reingest` | Index a document again |
| `GET /collections/{id}/jobs/{job}` | Job status |
| `POST /collections/{id}/search` | Ranked passages, no answer |
| `POST /collections/{id}/ask` | One routed answer with `route`, citations, optional `include_contexts` / `include_sql` |
| `POST /collections/{id}/chat/stream` | Streaming chat (SSE: `conversation`, `status`, `delta`, `done` / `error`) |
| `GET /collections/{id}/conversations[/{conv}]` · `DELETE` | Saved conversations |
| `GET /collections/{id}/documents/{doc}/original` | The stored original (PDFs open at `#page=N`) |
| `GET /health` | Liveness |

---

## Development

```bash
make check
```

Expected: inside Docker, `ruff check` and `pytest` pass for the API, and the web app's tests, type check, and production build pass. Tests use mocks and never call real services.

| Path | Contents |
|---|---|
| `src/app/api/` | `main.py` (app), `routes.py` (all HTTP routes), `auth.py`, `answer_pipeline.py`, `question_router.py` |
| `src/app/rag/` | `services/pipeline.py` (parse and chunk), `ingestion/`, `retrieval/` (fusion, rerank, neighbors), `routing/` (rewriter, router, summary, planner, executor), `structured/` (tables, SQL guard), `graph/`, `storage/`, `providers/` (Gemini, Jina, Document AI, TypeSafe), `prompts/prompts.py` (all prompt text), `memory/` |
| `src/app/schema/models.py` | Every Pydantic request, response, and provider model |
| `src/app/config/settings.py` | Every setting and tunable limit, read from the environment |
| `src/app/db/` | Migration runner, SQL migrations `0001`–`0012`, queries, per-collection dataset access |
| `src/app/workers/` | Celery app and tasks |
| `src/app/guardrails/` | NeMo rails, injection scan, leak check |
| `src/app/observability/` | Logs, metrics, `llm_usage`, Langfuse |
| `src/app/mcp/` | MCP server and typed API client |
| `src/tests/` | pytest suite (about 55 files) |
| `apps/web/` | Next.js app (`app/page.tsx` upload, `app/chat/page.tsx` chat, `lib/` API and stream clients) |
| `ops/` | Compose file, Dockerfile, Prometheus and Grafana config, eval and backfill scripts |
| `evals/` | Versioned eval datasets and reports |

Conventions (see [CLAUDE.md](CLAUDE.md) and [.claude/rules/](.claude/rules/)):
- Prompts live only in `prompts.py` and limits only in `settings.py`.
- Every model call is wrapped in `llm_stage(...)` so its cost is logged.
- SQL is parameterized.
- Every function has type hints and a docstring.
- Lines are at most 100 characters.

Other useful targets: `make logs`, `make down`, `make migrate`, `make graph COLLECTION_ID=…` (build the knowledge graph for documents already indexed), `make communities COLLECTION_ID=…`, `make injection-scan COLLECTION_ID=…`, `make metrics-targets`.

---

## Configuration

All settings are in [.env.example](.env.example) with comments. The ones you are most likely to tune:

| Setting | Default | Effect |
|---|---|---|
| `GEMINI_MODEL` / `GEMINI_SUMMARY_MODEL` | `gemini-3.5-flash` / `-flash-lite` | Answer model and small helper model |
| `RETRIEVAL_VECTOR_WEIGHT` / `RETRIEVAL_KEYWORD_WEIGHT` | 0.3 / 0.7 | Fusion weights |
| `RERANK_CANDIDATES` / `ANSWER_TOP_K` | 40 / 20 | Candidates reranked and passages kept |
| `ANSWER_CONTEXT_MAX_CHARS` | 16000 in Compose | Passage text cap per answer |
| `NEIGHBOR_CHUNKS` | 1 | Chunks added before and after top passages |
| `GRAPH_ENABLED`, `RETRIEVAL_GRAPH_WEIGHT` | off, 0 | Knowledge graph build and retrieval branch |
| `GRAPH_BROAD_ROUTE` | off | Trial `broad` route |
| `TABLE_SQL_TIMEOUT_MS`, `TABLE_MAX_RESULT_ROWS` | 15000, 50 | SQL limits |
| `PLAN_MAX_STEPS`, `PLAN_MAX_PARALLEL_STEPS` | 4, 4 | Multistep plan size and parallelism |
| `GUARDRAILS_ENABLED`, `GUARDRAILS_DOC_ACTION` | true, `wrap` | Guard rails and handling of flagged chunks |
| `*_THINKING_LEVEL`, `*_TIMEOUT_MS` | `low`, per stage | Speed versus depth per model call |
| `LLM_PRICES_PER_MTOK` | `{}` | Per-model prices for the cost metrics |

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `make up` says `Set POSTGRES_PASSWORD` or `RAG_READONLY_PASSWORD` | The value is missing in `.env` |
| OpenSearch container exits | Run the `vm.max_map_count` command |
| Document stays `queued` | The worker is not running. Check `make logs`. |
| Document is `failed` | Read the worker logs. The UI shows a safe error message. |
| Table questions return 502 | `rag_readonly` has no login or the wrong password (Quick start step 3), or the password contains `@` |
| Every answer has `route: hybrid` | `TYPESAFE_API_KEY` is empty (log line `router_not_configured`) |
| Scanned PDF has no text | `DOCUMENT_AI_PROCESSOR_ID` or credentials are not set |
| `/ask` returns 503 | The Gemini or Jina key is missing or invalid, or the provider is down |

---

## Project status

Milestones are tracked in [docs/plan.md](docs/plan.md).

| Milestone | State |
|---|---|
| 1. Local document workflow (upload, index, cited chat, source viewer) | Done |
| 2. Repeatable and private ingestion | Partly built: Google token auth, per-collection authorization, duplicate detection, reingest and retry. Not built: web sign-in, artifact leases and caches, embedding-profile migration, Redis turn cache. |
| 3. Production retrieval and formats | Mostly built: hybrid + rerank + graph branch, Docling + Document AI, routing, summaries, plan-and-execute. Open: vision path, mixed scanned and text PDFs, latency budget. |
| 4. Exact spreadsheet answers | Core built: typed tables, guarded SQL, multistep joins. Open: dataset versions, units and currency, charts. |
| 5. Quality and diagnostics | Built: metrics, dashboards, Langfuse, eval suites. Open: CI eval run, reviewed baseline. |
| 6. Google Cloud deployment (Terraform, GKE) | Not started. The code has the cloud seams (`APP_MODE=cloud`, Cloud Storage, Vertex AI). |
| 7. More sources (URLs, Drive, SharePoint) | PPTX done. Connectors not started. |

---

## Further reading

- [docs/architecture.md](docs/architecture.md): components, API contracts, routes, SQL safety, cache identities, guard rails, observability
- [docs/plan.md](docs/plan.md): milestones, acceptance checks, current status
- [CHANGELOG.md](CHANGELOG.md): every design decision with the measurement behind it ([ARCHIVE.md](ARCHIVE.md) for older entries)
- [CLAUDE.md](CLAUDE.md): project conventions
