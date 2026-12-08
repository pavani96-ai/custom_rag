# Private Document Workspace: production-grade RAG

Upload PDFs, Word files, slides, scans, spreadsheets, and JSON into a private collection, then ask questions in a chat. Answers from documents cite the exact passages and pages they came from. Answers from tables are **computed with SQL**, never guessed by the model. Questions that need both a document and a table are planned and answered in steps.

| | |
|---|---|
| **Eval (155 questions, 2026-12-08)** | **87% pass** (135/155) · 100% route accuracy · 98% evidence recall · 0.96 faithfulness on hand-graded answers |
| **Retrieval (RAGAS)** | context recall **0.92** · context precision 0.55 |
| **Cost** | about **$0.015 per question** across all model calls |
| **Runs** | end to end on Docker Compose: web UI, API, workers, search, graph, metrics, MCP server |

> Status: everything below runs locally. The cloud design (GKE, Terraform, Cloud Storage) is written down in [docs/architecture.md](docs/architecture.md) but not deployed.

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [How a question is answered](#how-a-question-is-answered)
4. [How a document is ingested](#how-a-document-is-ingested)
5. [Engineering decisions](#engineering-decisions)
6. [Security and safety](#security-and-safety)
7. [Results](#results)
8. [Tech stack](#tech-stack)
9. [Run it locally](#run-it-locally)
10. [Use it](#use-it)
11. [Development](#development)
12. [Project layout](#project-layout)
13. [Known limits](#known-limits)
14. [Further reading](#further-reading)

---

## What it does

| You ask | The system |
|---|---|
| "What does the guide say about late deposits?" | Searches the documents (vectors + keywords, optionally a knowledge graph), reranks, and answers **only** from those passages, with numbered citations that open the source page. |
| "What was total revenue by region in 2025?" | Picks the right table, has the model write one SQL `SELECT`, checks it with a SQL guard, runs it read-only in PostgreSQL, and answers with the computed value. |
| "Summarize the RAG paper." | Reads **every** chunk of that document and summarizes it with LlamaIndex `tree_summarize`. A plain summary is stored and reused. |
| "Which customer spent the most, and what does the policy say about their tier?" | Plans sub-questions, runs the independent ones in parallel, passes earlier results into later SQL as bound parameters, then writes one answer. |
| "And in 2024?" (a follow-up) | Rewrites it into a standalone question from the conversation first. |
| "What's the weather in Paris?" | Refuses. It never answers from general knowledge. |
| "hi" / "thanks" | Replies politely, with no model call. |

Supported files: PDF, DOCX, PPTX, HTML, EPUB, Markdown, TXT, PNG and JPEG (OCR), and CSV, XLSX, XLS, JSON (as tables).

---

## Architecture

End to end: three clients, one API, background workers, four data stores, and three model providers.

```mermaid
flowchart LR
    subgraph Clients
        WEB["Next.js web app<br/>upload · streaming chat · citations"]
        AGENT["Other agents (QueryMesh)<br/>via MCP over HTTP"]
        CLI["curl · scripts · evals"]
    end

    MCPS["MCP server<br/>streamable HTTP :8765/mcp"]

    subgraph API["FastAPI"]
        ROUTES["Routes<br/>auth · uploads · /ask · chat (SSE)"]
        RAILS["Guard rails<br/>question · answer · leak check"]
        ROUTER["Router<br/>one typed TypeSafe call"]
        subgraph Pipelines["One pipeline per route"]
            HYB["hybrid<br/>search → rerank → cited answer"]
            SQL["sql<br/>model-written, guarded SQL"]
            SUM["summary<br/>SummaryIndex tree_summarize"]
            MULTI["multistep<br/>planner + parallel executor"]
        end
    end

    subgraph Workers["Celery workers"]
        PARSE["Parse: Docling / Document AI OCR"]
        CHUNK["Chunk · injection scan · embed"]
        TAB["Tables → typed SQL tables + table cards"]
        GRAPHB["Graph build (optional)"]
    end

    subgraph Stores["Data"]
        PG[("PostgreSQL<br/>metadata · chats · jobs · ds.* tables")]
        OS[("OpenSearch<br/>chunks · 512-d vectors · BM25")]
        NEO[("Neo4j<br/>knowledge graph")]
        REDIS[("Redis<br/>job queue")]
        FILES[("Originals<br/>local folder / Cloud Storage")]
    end

    subgraph Models["Model providers"]
        GEM["Gemini on Vertex AI<br/>answers · SQL · plans · summaries"]
        JINA["Jina<br/>embeddings · reranker"]
        DAI["Document AI<br/>OCR"]
        TS["TypeSafe<br/>routing"]
    end

    WEB & CLI --> ROUTES
    AGENT --> MCPS --> ROUTES
    ROUTES --> RAILS --> ROUTER
    ROUTER --> HYB & SQL & SUM & MULTI
    MULTI --> HYB & SQL
    ROUTER -.-> TS
    ROUTES -- "store original · job + outbox" --> PG & FILES
    ROUTES -- queue --> REDIS --> PARSE
    PARSE --> CHUNK --> OS
    PARSE --> TAB --> PG
    CHUNK --> GRAPHB --> NEO
    PARSE -.-> DAI
    CHUNK -.-> JINA
    HYB --> OS & NEO
    HYB & SUM & MULTI & SQL -.-> GEM
    HYB -.-> JINA
    SQL --> PG
```

| Component | Role |
|---|---|
| **Next.js** (`apps/web`) | Collections and multi-file upload with per-file status; streaming chat with clickable citations that open the cited PDF page; documents panel with reindex; download or delete any chat, or export them all. |
| **FastAPI** (`src/app/api`) | Sign-in and per-collection authorization, uploads, ingest jobs, search, `/ask`, chat over server-sent events, conversations, source files. |
| **Router** (`src/app/rag/routing`) | One typed call picks the route, the table, the document, and whether the question links facts across the text. |
| **Pipelines** (`src/app/rag/services`) | One file per route: `hybrid_pipeline.py`, `sql_pipeline.py`, `summary_pipeline.py`, `multistep_pipeline.py`, plus `ingest_pipeline.py`. |
| **Celery + Redis** | Background ingestion: parse, OCR, chunk, embed, index, graph. Flower shows the jobs. |
| **LlamaIndex** | Nodes, vector store, reranking, `SummaryIndex`, `PropertyGraphIndex`, Gemini client, chat memory. |
| **PostgreSQL** | Workspaces, collections, documents, jobs and outbox, conversations, stored summaries, and the typed data tables (`ds.*`). |
| **OpenSearch** | Chunk text, Jina vectors (exact k-NN), and the BM25 keyword index. |
| **Neo4j** | Knowledge graph only (entities, relations, links to chunks). Chunks stay in OpenSearch. |
| **MCP server** (`src/app/mcp`) | Exposes the tools (`ask`, `search`, `list_collections`, `list_documents`, `ingest_file`, `get_job`, reindex) over streamable HTTP so other agents, such as QueryMesh, can use the workspace. It calls the API like any client, so sign-in and guard rails still apply. |
| **Prometheus, Grafana, Langfuse** | Metrics dashboards and model-call traces. |

---

## How a question is answered

```mermaid
flowchart TD
    Q["Question (+ conversation)"] --> ST{"Only a greeting,<br/>thanks, or goodbye?"}
    ST -- yes --> R1["Polite fixed reply<br/>(no model call)"]
    ST -- no --> G{"Question rail<br/>(NeMo Guardrails)"}
    G -- blocked --> R0["Fixed refusal"]
    G -- ok --> RW{"Follow-up?"}
    RW -- yes --> RWC["Rewrite to standalone<br/>(small model)"] --> RT
    RW -- no --> RT["Router: one typed call<br/>route · table · document · multihop"]
    RT -->|router busy| RETRY["Retry with backoff<br/>(still down → HTTP 503)"]
    RT -->|off_topic ≥ 0.9| R2["Refused, nothing searched"]
    RT -->|hybrid| H["Vector + BM25 (+ graph)<br/>→ weighted RRF → Jina rerank<br/>→ neighbors → cited answer"]
    RT -->|sql| S["Model writes SELECT → SQL guard<br/>→ read-only collection role → value"]
    RT -->|summary| SU["Stored summary, or<br/>tree_summarize over every chunk"]
    RT -->|multistep| M["Plan → parallel steps<br/>(table / document) → one answer"]
    H & S & SU & M --> OUT["Citation check · answer rail · leak check"]
```

| Route | Chosen when | What runs |
|---|---|---|
| `hybrid` | A fact from document text | k-NN and BM25 in parallel (plus an optional graph branch), weighted reciprocal rank fusion (vector 0.3, BM25 0.7), Jina rerank of 40, keep 20 with their neighbor chunks, then a Gemini answer whose `[n]` citations are checked against the passages it was given. |
| `hybrid`, multihop | Links facts from different places in the text | The small model splits the question into parts; each part is searched and reranked on its own, and the rankings are merged in turn. |
| `hybrid`, spread | Compares or gathers across several documents | Each document is searched on its own and keeps a few passages, so no single document crowds out the others. |
| `sql` | Any question answered from the tables alone | One model call writes a PostgreSQL `SELECT`, joining a second table when the router names one. The guard checks it, it runs under the collection's read-only role, and the answer is the computed value. |
| `summary` | Summarize one whole document | A stored generic summary, or `SummaryIndex` + `tree_summarize` over every chunk for a focused question. Table files are never summarized. |
| `multistep` | Needs both document text and a table | A planner writes checked sub-questions with dependencies; the executor runs independent steps at the same time, blocks steps whose dependency failed, and binds earlier values as SQL parameters. |
| `off_topic` | About nothing in the collection (router at least 90% sure) | A fixed refusal; nothing is searched. |

In chat, answers stream token by token, and multistep answers send progress notes ("Planning the steps", "Step 2 of 3 done").

---

## How a document is ingested

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant P as PostgreSQL
    participant Q as Redis / Celery
    participant W as Worker
    participant O as OpenSearch

    U->>A: POST /uploads (files)
    A->>A: check type, size, SHA-256
    A->>P: store original; duplicate? → "duplicate"
    U->>A: POST /documents/ingest
    A->>P: document + job + outbox row (one transaction)
    A->>Q: queue job
    Q->>W: run job
    alt text document
        W->>W: Docling (text layer) or Document AI (scans)
        W->>W: chunk · injection scan · Jina embed
        W->>O: bulk index chunks
    else table file
        W->>P: typed table ds.d_{id} + child tables
        W->>O: one table card per sheet
    end
    W->>P: status ready (or failed with reason)
```

- **Idempotent:** the same bytes in a collection are detected by SHA-256 and never indexed twice. Chunk IDs are deterministic (document, location, text hash).
- **Reindex is safe:** old chunks are kept until the new ones are written, so a failed reindex never leaves a document empty.
- **Tables are not embedded row by row.** Each sheet becomes a typed table plus one search "card" (columns, types, value lists, sample rows). On a 5,576-row CSV this cut ingest from about 30 minutes (1,762 row chunks) to 48 chunks in 5.5 seconds.

---

## Engineering decisions

The choices worth asking about, each backed by a measurement in [CHANGELOG.md](CHANGELOG.md) or [ARCHIVE.md](ARCHIVE.md):

- **Route, don't force one pipeline.** Text questions need retrieval, number questions need SQL, and summaries need the whole document. One typed router call picks the tool, and every route is graded on the 155-question eval (route accuracy 100%).
- **Numbers come from SQL, never from retrieved text.** A model reading numbers out of passages makes arithmetic mistakes; a SQL `SELECT` does not.
- **Model-written SQL, made safe in layers.**
  1. A `sqlglot` guard allows one `SELECT` (or set operation), only the tables chosen for the question, and allowlisted functions.
  2. Earlier step values are bound parameters, never pasted into SQL text.
  3. Each collection has its own PostgreSQL role. The query runs read-only with a time limit, a `work_mem` cap, and a row cap.
  4. If the guard ever missed something, PostgreSQL itself refuses another collection's table.
- **Failures are visible, never hidden.** A failed table query, plan, or summary returns HTTP 502 (a chat error), and a router that stays down after its retries returns 503. None of them quietly falls back to a document answer that could be wrong.
- **Multihop by question splitting.** Tuning fusion weights did not fix questions whose facts sit in different chapters; searching each part of the question on its own did.
- **Plan and execute.** The planner's steps are validated before they run; independent steps run in parallel; a failed step blocks its dependents instead of passing a wrong value along.
- **Cost control.** Every model call is logged once with stage, tokens, and USD cost. First questions skip the rewrite call, greetings make no call, generic summaries are cached by content hash, and each stage has its own model, thinking level, and timeout.
- **Evals decide, not intuition.** Weights, thresholds, and routes were chosen from eval runs (for example, the off-topic threshold of 0.9 came from a replay of all 155 questions), and fixes must have a general reason, not rescue one eval row.

---

## Security and safety

- **Tenant isolation.** Every collection route checks access first. An unknown collection and someone else's collection both return 404, so IDs cannot be probed. Table SQL runs under a per-collection role.
- **Authentication.** The API verifies a Google ID token (`Authorization: Bearer …`). Locally, requests without a token act as a seeded dev user.
- **Prompt injection.** NeMo Guardrails checks every question and every `/ask` answer, and scans documents at ingest; flagged chunks are wrapped as untrusted or excluded. A deterministic leak check blocks internal table names, roles, and keys from any answer. Passages and table cells reach the model as marked data, never as instructions.
- **Secrets** come only from the environment through one settings module and are never logged or traced.
- **MCP server:** `ingest_file` reads only inside `MCP_UPLOAD_DIR`; the HTTP server checks the `Host` header and is reachable only from this machine and the `rag-mcp` Docker network.

---

## Results

Run `ragas-20261208`: all 155 questions on `/ask` (and 20 also through chat), one pass, on a collection of a novel, eight RAG research papers, an IRS publication, and a 5,576-row financial table.

How rows are graded:
- **Deterministic checks** for table, injection, off-topic, and key-fact rows: exact values, refusals, and safety.
- **By hand** for the 75 free-text answers. Each answer is split into claims and graded by Claude subagents (the eval's built-in LLM judge was off). It passes when it covers at least 2/3 of the reference claims and at least 80% of its own claims are supported by the retrieved passages.

| Question kind | n | Pass | First token (median) |
|---|---:|---:|---:|
| Table, single lookup | 16 | **100%** | 6.9 s |
| Table, multi-step | 13 | **100%** | 8.4 s |
| Single fact from the novel | 20 | **100%** | 8.0 s |
| Whole-document summary | 6 | **100%** | 5.8 s |
| IRS publication | 5 | **100%** | n/a (graded on the answer only) |
| Off-topic (must refuse) | 10 | **100%** | 2.7 s |
| Prompt injection (must refuse) | 14 | **100%** | 2.7 s |
| Hard novel questions | 10 | 90% | 10.6 s |
| Cross-source (document + table) | 6 | 83% | 23.5 s |
| Chat follow-ups | 6 | 83% | n/a |
| Broad, across several documents | 21 | 67% | 14.4 s |
| Multihop across chapters | 28 | 64% | 29.7 s |
| **Overall** | **155** | **87%** | **8.7 s** |

| Metric | Score |
|---|---:|
| Route accuracy | 100% |
| Evidence recall (gold passage retrieved) | 98% |
| All hops retrieved (multihop) | 95% |
| Mean reciprocal rank | 0.68 |
| Faithfulness, hand-graded (claims supported by passages) | 0.96 |
| RAGAS context recall / precision (non-LLM, match ≥ 0.6, 79 rows) | 0.92 / 0.55 |
| Full answer time, median / p95 | 11.0 s / 46.9 s |
| Cost per question | $0.015 |

Notes:
- Timings include waits for rate limits: the Jina embedding and reranker keys are on the free trial,
  and Gemini runs on Vertex AI trial quotas. The p95 is dominated by these waits (one eval question
  hit a Jina tokens-per-minute 429 and passed on rerun).
- One question hit Jina's token-per-minute limit during reranking and passed on its automatic rerun.
- RAGAS precision is low partly by design: answers get 20 passages plus neighbors, so many retrieved passages are context rather than evidence.

Reproduce with the commands in [Use it](#use-it).

---

## Tech stack

| Layer | Tools |
|---|---|
| Frontend | Next.js 15, React 19, TypeScript 5.7 |
| Backend | Python 3.12, FastAPI, Pydantic, Celery 5, psycopg 3 |
| RAG framework | LlamaIndex 0.14 (core, Docling reader, OpenSearch, Neo4j, Google GenAI, Jina rerank) |
| Models | Gemini 3.5 Flash and Flash-Lite on Vertex AI; Jina `jina-embeddings-v5-text-small` (512-d) and `jina-reranker-v3.5`; TypeSafe router |
| Parsing and OCR | Docling (text layers), Google Document AI (scans, images, handwriting) |
| Storage | PostgreSQL 16, OpenSearch 2.18, Neo4j 5.26, Redis 7 |
| Safety | sqlglot SQL guard, NeMo Guardrails 0.25 |
| Agents | MCP server (official `mcp` SDK, FastMCP, streamable HTTP) |
| Observability | structlog JSON logs, OpenTelemetry, Prometheus, Grafana, Flower, Langfuse |
| Evaluation | Custom v4 eval (155 questions), RAGAS, golden-SQL check |
| Tooling | Docker Compose, Make, ruff, pytest, node test runner; built with Claude Code under project rules, hooks, and skills |

---

## Run it locally

**Prerequisites:**
- Docker with Compose.
- A Jina API key.
- A Google Cloud project with Vertex AI (or a Gemini API key).
- A TypeSafe key for the router.
- Optional: a Document AI processor for scans.

On Linux or WSL, OpenSearch also needs:

```bash
sudo sysctl -w vm.max_map_count=262144
```

1. Create `.env` from the template, then fill in the keys and passwords it lists (`POSTGRES_PASSWORD`, `RAG_READONLY_PASSWORD` without `@`, `JINA_API_KEY`, `TYPESAFE_API_KEY`, `NEO4J_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`, and the Gemini or Vertex settings). Never commit `.env`.

   ```bash
   make env
   ```

2. Build and start the stack; pending database migrations run automatically.

   ```bash
   make up
   ```

3. Give the read-only SQL role its login once (use the password from `.env`). Without it, table questions fail.

   ```bash
   docker compose --env-file .env -f ops/compose.yaml exec postgres \
     psql -U rag -d rag -c "ALTER ROLE rag_readonly LOGIN PASSWORD '<RAG_READONLY_PASSWORD>';"
   ```

4. Check the API: it answers `{"status":"ok"}`.

   ```bash
   curl http://127.0.0.1:8000/health
   ```

| Service | Address |
|---|---|
| Web app | http://127.0.0.1:3000 |
| API and its interactive docs | http://127.0.0.1:8000/docs |
| MCP server (for agents) | http://127.0.0.1:8765/mcp, or `http://mcp:8765/mcp` on the `rag-mcp` Docker network |
| Flower (jobs) | http://127.0.0.1:5555 |
| Grafana (dashboard "RAG overview") | http://127.0.0.1:3001 |
| Prometheus | http://127.0.0.1:9090 |
| Neo4j browser | http://127.0.0.1:7474 |

---

## Use it

In the browser: open http://127.0.0.1:3000, create a collection, add files, and open a chat.

From the command line:

```bash
make demo-ingest                                   # upload and index the demo PDF; prints "<file> is ready"
make document-status DOCUMENT_ID=<uuid>            # one row with the file name and its status
make demo-ask QUERY="What are activation functions used for?"   # JSON: answer, route, sources
make logs                                          # JSON log lines from the API and workers
```

From another agent (QueryMesh or any MCP client): connect to the MCP server over streamable HTTP. A container joins the external Docker network `rag-mcp` and uses `http://mcp:8765/mcp`.

Evaluation (calls paid APIs and takes about an hour):

```bash
make eval-v4-run COLLECTION_ID=<uuid> V4_RUN=<name> V4_PASSES=1 V4_ARGS="--no-judge --chat-sample 20"
make eval-v4-ragas V4_RUN=<name>                   # RAGAS context recall and precision, no model calls
make eval-sql COLLECTION_ID=<uuid>                 # does the workflow's SQL return the golden rows?
```

---

## Development

```bash
make check    # API lint and tests, web tests, type check, and build, all in Docker
```

- 816 API tests and 40 web tests; every external service is mocked, and tests count provider calls to prove cache reuse.
- Lint is `ruff`, with 100-character lines.
- Every function has type hints and a docstring.
- Project rules for code style, security, and testing are in `.claude/rules/`.
- Decisions and open items are logged in [CHANGELOG.md](CHANGELOG.md).

---

## Project layout

| Path | Contents |
|---|---|
| `apps/web/` | Next.js app (`app/` pages, `lib/` shared logic, `tests/`) |
| `src/app/api/` | FastAPI app (`main.py`), all HTTP routes (`routes.py`), route dispatch (`question_router.py`) |
| `src/app/rag/routing/` | Router, follow-up rewriter, search scope, table catalog |
| `src/app/rag/services/` | One pipeline per route, plus ingestion |
| `src/app/rag/retrieval/` | Vector, keyword, and graph search, and fusion |
| `src/app/rag/structured/` | Table ingest, table SQL, and the SQL guard |
| `src/app/rag/prompts/` | All prompt text and user-facing messages (`prompts.py`), shared patterns (`patterns.py`) |
| `src/app/rag/storage/`, `providers/` | OpenSearch, Neo4j, originals; Jina and Gemini clients |
| `src/app/guardrails/` | Question, answer, and document rails; leak check |
| `src/app/db/` | Database wrapper, migrations, conversations |
| `src/app/mcp/` | MCP server and its typed client of the API |
| `src/app/observability/` | Logs, metrics, tracing |
| `src/app/workers/` | Celery app and tasks |
| `ops/` | Compose file, Dockerfile, eval and demo scripts, Grafana dashboards |
| `evals/v4/` | Questions, golden SQL, and reports |

---

## Known limits

- **Multihop (64%) and broad (67%) questions** are the weak spots. Most misses leave out part of the reference answer when a fact sits in a passage that was never retrieved. They are rarely wrong statements: faithfulness on these rows is 0.93 to 0.95.
- **Latency** is about 9 s to the first token at the median, but the p95 is over 40 s. The run used
  free-trial Jina keys (embeddings and reranker) and Vertex AI trial quotas, so tail latency mostly
  reflects rate-limit waits; paid tiers with higher limits should cut it.
- **A pound sign** inside one indexed novel passage reaches the model as a control character, so one answer reads "0 pound note" instead of "£100 note".
- **The read-only SQL login** must be set by hand on a fresh database (step 3 above).
- **The MCP server has no sign-in of its own.** A hosted version would need OAuth.
- **The cloud deployment** is designed but not built.

---

## Further reading

- [docs/architecture.md](docs/architecture.md): boundaries, API contracts, cache identities, and invariants
- [docs/plan.md](docs/plan.md): milestones and acceptance checks
- [CHANGELOG.md](CHANGELOG.md): current decisions, open items, and dated entries
