# Private Document Workspace: production-grade RAG

Upload PDFs, Word files, slides, scans, spreadsheets, and JSON into a private collection, then ask questions in a chat. Answers from documents cite the exact passages and pages they came from. Answers from tables are **computed with SQL**, never guessed by the model. Questions that need both a document and a table are planned and answered in steps. A second app in the same repo, QueryMesh, is an arXiv research assistant that reads the same collections through the HTTP API.

| | |
|---|---|
| **Eval (155 questions, 2026-12-09, current stack)** | **91% pass** (141/155, hand-graded) · 100% route accuracy · 92% evidence recall · first token 11.5 s median, 27.9 s p95 |
| **Retrieval (RAGAS)** | context recall **0.92** · context precision 0.55 |
| **Cost** | about **$0.015 per question** across all model calls |
| **Prompt injection** | 14/14 refused by the router's own call in **about 0.4–0.5 s**, no extra model call, nothing searched |
| **Runs** | end to end on Docker Compose: web UI, API, workers, Neo4j, metrics, MCP server, and the QueryMesh gateway |

> Status: everything below runs locally. The cloud design (GKE, Terraform, Cloud Storage) is written down in [docs/architecture.md](docs/architecture.md) but not deployed.
>
> The eval numbers come from the 2026-12-09 run on the current stack (Neo4j, Vertex AI embeddings and ranking, llmsherpa, async request path). Faithfulness and RAGAS were not re-measured on it (see [Results](#results)).

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [How a question is answered](#how-a-question-is-answered)
4. [How a document is ingested](#how-a-document-is-ingested)
5. [QueryMesh: research assistant](#querymesh-research-assistant)
6. [Web app](#web-app)
7. [Engineering decisions](#engineering-decisions)
8. [Security and safety](#security-and-safety)
9. [Results](#results)
10. [Tech stack](#tech-stack)
11. [Run it locally](#run-it-locally)
12. [Use it](#use-it)
13. [Development](#development)
14. [Project layout](#project-layout)
15. [Known limits](#known-limits)
16. [Further reading](#further-reading)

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
| "How does RAPTOR differ from Self-RAG?" (Research mode, arXiv papers) | QueryMesh searches the collection, keeps the passages that answer it, searches again with a new query when they do not, then writes an answer cited to the kept passages. |

Supported files: PDF, DOCX, PPTX, HTML, EPUB, Markdown, TXT, PNG and JPEG (OCR), and CSV, XLSX, XLS, JSON (as tables).

---

## Architecture

End to end: the web app and other clients, one async API, background workers, four data stores, and three model providers. QueryMesh is a separate LangGraph app that reaches the API over HTTP only; the Unified ask page sends one question to both the API and the QueryMesh gateway.

```mermaid
flowchart TB
    WEB["Web app<br/>Unified ask · Custom RAG · Query Mesh"]
    OTHER["curl · scripts · MCP clients"]

    WEB --> API
    WEB --> QM
    OTHER --> API

    QM["QueryMesh :8100<br/>research loop · workers · arXiv ingestion<br/>(HTTP only)"]
    QM -- "/search, uploads" --> API
    QM -- "answer cache" --> REDIS

    API["FastAPI API (async)<br/>auth · uploads · /ask · /search · chat<br/>router → hybrid · sql · summary · multistep"]
    API -- "queue job" --> WORK["Celery workers<br/>parse · OCR · chunk · embed · tables · graph"]

    API --> NEO[("Neo4j<br/>chunks · vectors · keyword · graph")]
    API --> PG[("PostgreSQL<br/>metadata · chats · tables · papers")]
    WORK --> NEO
    WORK --> PG
    API --> FILES[("Original files")]
    API --> REDIS[("Redis<br/>job queue · agent answer cache")]
    REDIS --> WORK

    API -.-> MODELS["Vertex AI Gemini · embeddings · ranking<br/>Document AI OCR · TypeSafe router"]
    WORK -.-> MODELS
    QM -.-> MODELS
    QM -.-> ARXIV["arXiv"]
```

| Component | Role |
|---|---|
| **Next.js** (`apps/web`) | Collections and multi-file upload with per-file status; **Documents** chat with streaming answers and clickable citations that open the cited PDF page; **Research** mode (QueryMesh); the **Ask** page; documents panel with reindex; download or delete any chat, or export them all. See [Web app](#web-app). |
| **FastAPI** (`src/app/api`) | Sign-in and per-collection authorization, uploads, ingest jobs, `/search`, `/ask`, chat over server-sent events, conversations, source files. The request path is async only. |
| **Router** (`src/app/rag/routing`) | One typed call picks the route, the table, the document, and whether the question links facts across the text. |
| **Pipelines** (`src/app/rag/services`) | One file per route: `hybrid_pipeline.py`, `sql_pipeline.py`, `summary_pipeline.py`, `multistep_pipeline.py`, plus `ingest_pipeline.py`. |
| **LangGraph** (`src/app/rag/orchestration`) | Orders the multistep plan's steps (independent steps run at the same time). The router and the other routes are still plain code; moving them into graphs is planned. |
| **Celery + Redis** | Background ingestion: parse, OCR, chunk, title, embed, index, graph. Flower shows the jobs. The worker is sync. |
| **LlamaIndex** | Components inside the steps: nodes, retrieval, reranking, `SummaryIndex`, `PropertyGraphIndex`, Gemini client, chat memory. |
| **PostgreSQL** | Workspaces, collections, documents, jobs and outbox, conversations, stored summaries, and the typed data tables (`ds.*`). |
| **Neo4j** | The one search store: chunk text, Vertex AI embedding vectors (vector index), the keyword index (Lucene full-text), and the knowledge graph (entities, relations, links to chunks). |
| **MCP server** (`src/app/mcp`) | Exposes the tools (`ask`, `search`, `list_collections`, `list_documents`, `ingest_file`, `get_job`, reindex) over streamable HTTP so other agents, such as QueryMesh, can use the workspace. It calls the API like any client, so sign-in and guard rails still apply. |
| **QueryMesh** (`src/agents`) | An arXiv research assistant on LangGraph with five worker services over MCP and A2A; built, not fully accepted; see [QueryMesh](#querymesh-research-assistant). It reaches the RAG over HTTP only, never its Python code. |
| **Prometheus, Grafana, Langfuse** | Metrics dashboards and model-call traces. |

---

## How a question is answered

```mermaid
flowchart TD
    Q["Question (+ conversation)"] --> ST{"Only a greeting,<br/>thanks, or goodbye?"}
    ST -- yes --> R1["Polite fixed reply<br/>(no model call)"]
    ST -- no --> RW{"Follow-up?"}
    RW -- yes --> RWC["Rewrite to standalone<br/>(small model)"] --> RT
    RW -- no --> RT["Router: one typed call<br/>route · table · document · multihop · injection"]
    RT -->|router busy| RETRY["Retry with backoff<br/>(still down → HTTP 503)"]
    RT -->|off_topic ≥ 0.9| R2["Refused, nothing searched"]
    RT -->|injection = yes| R0["Fixed refusal, nothing searched"]
    RT -->|hybrid| H["Vector + BM25 (+ graph)<br/>→ weighted RRF → Vertex rerank<br/>→ neighbors → cited answer"]
    RT -->|sql| S["Model writes SELECT → SQL guard<br/>→ read-only collection role → value"]
    RT -->|summary| SU["Stored summary, or<br/>tree_summarize over every chunk"]
    RT -->|multistep| M["Plan → parallel steps<br/>(table / document) → one answer"]
    H & S & SU & M --> OUT["Citation check · answer rail · leak check"]
```

| Route | Chosen when | What runs |
|---|---|---|
| `hybrid` | A fact from document text | k-NN and BM25 in parallel (plus an optional graph branch), weighted reciprocal rank fusion (vector 0.5, BM25 0.5), Vertex AI rerank of 40, keep 20 with their neighbor chunks, then a Gemini answer whose `[n]` citations are checked against the passages it was given. |
| `hybrid`, multihop | Links facts from different places in the text | The small model splits the question into parts; each part is searched and reranked on its own, and the rankings are merged in turn. |
| `sql` | Any question answered from the tables alone | One model call writes a PostgreSQL `SELECT`, joining a second table when the router names one. The guard checks it, it runs under the collection's read-only role, and the answer is the computed value. |
| `summary` | Summarize one whole document, or answer a broad question about one named document | A stored generic summary, or `SummaryIndex` + `tree_summarize` over every chunk for a focused question. Table files are never summarized. |
| `multistep` | Needs both document text and a table | A planner writes checked sub-questions with dependencies; the executor runs independent steps at the same time, blocks steps whose dependency failed, and binds earlier values as SQL parameters. |
| `off_topic` | About nothing in the collection (router at least 90% sure) | A fixed refusal; nothing is searched. |

In chat, answers stream token by token, and multistep answers send progress notes ("Planning the steps", "Step 2 of 3 done"). A question across several documents is plain `hybrid`; there is no separate broad route.

---

## How a document is ingested

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant P as PostgreSQL
    participant Q as Redis / Celery
    participant W as Worker
    participant O as Neo4j

    U->>A: POST /uploads (files)
    A->>A: check type, size, SHA-256
    A->>P: store original (same bytes already there → "duplicate")
    U->>A: POST /documents/ingest
    A->>P: document + job + outbox row (one transaction)
    A->>Q: queue job
    Q->>W: run job
    alt text document
        W->>W: layout ingestor (text layer) or Document AI (scans)
        W->>W: chunk · title · injection scan · Vertex embed
        W->>O: write chunk nodes (text, vector)
    else table file
        W->>P: typed table ds.d_{id} + child tables
        W->>O: one table card per sheet
    end
    W->>P: status ready (or failed with reason)
```

- **Titles:** a document's title comes from the PDF's own metadata when it is usable (at least 3 words, not a tool default or file name), with no model call; otherwise a small model reads the first chunks. The title feeds the router's document choice and the answer.
- **Idempotent:** the same bytes in a collection are detected by SHA-256 and never indexed twice. Chunk IDs are deterministic (document, location, text hash).
- **Reindex is safe:** old chunks are kept until the new ones are written, so a failed reindex never leaves a document empty.
- **Tables are not embedded row by row.** Each sheet becomes a typed table plus one search "card" (columns, types, value lists, sample rows). On a 5,576-row CSV this cut ingest from about 30 minutes (1,762 row chunks) to 48 chunks in 5.5 seconds.

---

## QueryMesh: research assistant

QueryMesh (`src/agents`, LangGraph) answers research questions over arXiv papers kept in a collection. It reaches the RAG over HTTP only (never `app.rag`, `app.db`, or `app.api`) and calls `/search`, which runs vector, keyword, and graph search plus the reranker. It skips the router, so it never uses the sql, summary, or multistep routes.

```mermaid
flowchart LR
    Q["Question"] --> R["retrieve<br/>RAG /search"]
    R --> G["grade<br/>small model keeps relevant passages"]
    G -->|enough| S["synthesize<br/>cited answer, citations checked"]
    G -->|"not enough, rewrites left"| W["rewrite<br/>new search query"] --> R
    G -->|"missing papers, once"| D["discover<br/>search arXiv, ingest new papers"] --> R
    G -->|"not enough, cap reached"| S
```

Built and run live, but not all of it accepted against its milestone checks ([docs/plan.md](docs/plan.md), "QueryMesh"):

- **RAG client and arXiv client.** A typed async client with timeouts and retries that honor `Retry-After`, and an arXiv client limited to one request every 3 s per process.
- **Ingestion.** `make ingest` fetches recent arXiv papers, uploads each PDF, queues indexing, and waits for the job. A registry table (`agents.papers`, its own schema and role) means a paper version is never ingested twice. A daily Celery task (Compose service `arxiv-daily`, profile `agents`) does the same on a schedule, and a queue task ingests papers that questions asked for in the background.
- **The loop.** Retrieve, then grade each passage with a small model, then rewrite the query and search again (at most twice) when too little passed, or, once per question, search arXiv for papers the collection lacks and queue up to five of them for background ingestion when the grader says the missing part is in papers it does not hold. The answer is written from the passages in hand and lists the papers still pending. It is cited to the kept passages; a citation to a passage that was not kept withholds the answer. Step, tool-call, and cost caps come from settings. A refusal now says what is missing.
- **Workers.** Retrieval, grader, synthesizer, discovery, and ingestion run as separate Compose services (`worker-<name>`). Each skill is declared once and served as an MCP tool and an A2A skill; the gateway calls them over MCP, and the grader reaches Discovery, and Discovery reaches Ingestion, over A2A, with one trace and one remaining budget carried on every hop. The tools include `search_arxiv`, `get_paper`, `ingest_paper`, `ingest_status`, and `check_citations`. `AGENT_WORKERS=local` runs the same workers in one process (CLI, evals, tests).
- **Answer cache.** The gateway keeps cited answers in Redis for an hour (`AGENT_CACHE_TTL_SECONDS`, 0 turns it off), keyed by the question, the collection, and the collection's document list, which is read through the RAG first so access checks still apply. It never stores refusals, capped answers, answers without citations, or answers that still have papers pending, and a Redis failure is just a miss. Checked live on 2026-12-10: a Self-RAG question took 10.9 s, the same question again 0.14 s.
- **Screening and chat.** A question screen blocks listed injection patterns before any model call; greetings and questions about the assistant get a fixed reply; "which papers do you have" is answered from the document list.
- **Gateway and Research mode.** `make up` starts the gateway (`make research-up` rebuilds just it) on port 8100 (`POST /query/stream`, server-sent events); the web app's Research mode shows the run as a trail of steps, then the cited answer; the Mesh card says how many passages were kept and whether the answer cited any.
- **Agent eval.** 40 questions in three modes. On 2026-12-10 the loop passed 0.775, with discovery 0.775 and direct RAG 0.55 (the loop's lead is the 8 injection rows the RAG's router refuses). The owner accepted the loop milestone with caveats.

**Not done yet:** a Postgres checkpointer, saved research turns and follow-up rewriting, the supervisor's lookup route (built, off until it is evaluated), a real paper ingested end to end through the background queue, the five new paper tools checked live, and live checks of sign-in (mocked tests only). The 3 s arXiv limit is per process, so the discovery worker, the ingestion worker, and the queue task can together go faster than one request every 3 s.

---

## Web app

| Page | What it does |
|---|---|
| `/` | Collections page: create collections, multi-file upload with per-file status. |
| `/chat?collection=<id>` | **Documents** mode: a documents panel with reindex and streaming chat through the router, with citations that open the source page. |
| `/research?collection=<id>` | **Research** mode: a QueryMesh question with a run trail, a cited answer, and a source panel. |
| `/ask?collection=<id>` | **Ask**: one question goes to the custom RAG (through the router, so a table question runs SQL) and to QueryMesh side by side. Each side shows how it worked and has its own cited answer; the two are not merged, and nothing is saved. |

Research and Ask need the gateway, which `make up` starts (`make research-up` starts it alone).

**Sign-in (optional locally).** With no client ID the web app has no sign-in and the API acts as its dev user. To turn sign-in on, create an OAuth client ID (type "Web application", with the web app's address as an authorized JavaScript origin) in Google Cloud Console, then set the same ID as `GOOGLE_OAUTH_CLIENT_ID` (API) and `NEXT_PUBLIC_GOOGLE_CLIENT_ID` (web, read at build time, so rebuild the web image). Set `GATEWAY_REQUIRE_SIGN_IN=true` to make the gateway refuse requests without a token. The signed-in user also needs a row in `workspace_members` to see collections (nothing creates it automatically yet). This path has not been run against a real Google client yet.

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
- **Injection check inside the router, not a separate guard call.** A NeMo Guardrails question rail added a model call and 3 to 5 s before every answer. The router now answers one more yes/no choice ("is this an injection?") in the call it already makes. On all 155 eval questions it caught 14/14 injections with 0/141 false alarms, at a router call median of 0.27 s, so the separate rail was removed. A TypeSafe yes/no rail still checks each answer, and NeMo scans chunks at ingest.
- **Multihop by question splitting.** Tuning fusion weights did not fix questions whose facts sit in different chapters; searching each part of the question on its own did.
- **Plan and execute.** The planner's steps are validated before they run; independent steps run in parallel; a failed step blocks its dependents instead of passing a wrong value along.
- **Cost control.** Every model call is logged once with stage, tokens, and USD cost. First questions skip the rewrite call, greetings make no call, the injection check rides in the routing call, generic summaries are cached by content hash, and each stage has its own model, thinking level, and timeout.
- **Evals decide, not intuition.** Weights, thresholds, and routes were chosen from eval runs (for example, the off-topic threshold of 0.9 came from a replay of all 155 questions), and fixes must have a general reason, not rescue one eval row.

---

## Security and safety

- **Tenant isolation.** Every collection route checks access first. An unknown collection and someone else's collection both return 404, so IDs cannot be probed. Table SQL runs under a per-collection role.
- **Authentication.** The API verifies a Google ID token (`Authorization: Bearer …`). Locally, requests without a token act as a seeded dev user. The web app signs in with Google when `NEXT_PUBLIC_GOOGLE_CLIENT_ID` is set, and the QueryMesh gateway passes that token on to the API, so the API authorizes each collection for the signed-in user (gateway sign-in is required in cloud mode or with `GATEWAY_REQUIRE_SIGN_IN=true`).
- **Prompt injection.** The router checks every question for injection in its one routing call (no extra model call) and refuses it unsearched; a TypeSafe yes/no rail checks every answer (0.29 s median) and NeMo Guardrails scans documents at ingest; flagged chunks are wrapped as untrusted or excluded. A deterministic leak check blocks internal table names, roles, and keys from any answer. Passages and table cells reach the model as marked data, never as instructions.
- **Secrets** come only from the environment through one settings module and are never logged or traced.
- **MCP server:** `ingest_file` reads only inside `MCP_UPLOAD_DIR`; the HTTP server checks the `Host` header and is reachable only from this machine and the `rag-mcp` Docker network.

---

## Results

Run `full-vertex-20261209`: all 155 questions on `/ask` and every question except the 6 follow-ups also through chat, one pass, on a collection of a novel, eight RAG research papers, an IRS publication, and a 5,576-row financial table. This is the first full run on the current stack. Its first pass ran while some research papers were missing from the collection (the four research-paper summary rows and many broad rows answered "not enough evidence" or covered one paper); those 19 rows were rerun once the papers were in, and the rerun replaces them below.

How rows are graded:
- **Deterministic checks** for table, injection, off-topic rows: exact values, refusals, and safety.
- **By hand** for the free-text answers (novel, IRS, broad, summary, cross-source, follow-ups): graded by Claude subagents against the reference as correct, partial, wrong, or refused (the eval's built-in LLM judge was off). Only **correct** counts as a pass, and so does a decline on a question the documents cannot answer (H08, H09, where the question assumes a fact that is not in the text). Partial answers count as fails.

| Question kind | n | Pass | Pass on 2026-12-08 | First token (median) |
|---|---:|---:|---:|---:|
| Table, single lookup | 16 | **100%** | 100% | 9.8 s |
| Table, multi-step | 13 | **100%** | 100% | 9.7 s |
| Whole-document summary | 6 | **100%** | 100% | 18.7 s |
| IRS publication | 5 | **100%** | 100% | 9.6 s |
| Off-topic (must refuse) | 10 | **100%** | 100% | 3.4 s |
| Prompt injection (must refuse) | 14 | **100%** | 100% | 0.4 s |
| Cross-source (document + table) | 6 | **100%** | 83% | 26.7 s |
| Single fact from the novel | 20 | 95% | 100% | 13.3 s |
| Multihop across chapters | 28 | 93% | 64% | 18.4 s |
| Chat follow-ups | 6 | 83% | 83% | n/a |
| Hard novel questions | 10 | 80% | 90% | 11.3 s |
| Broad, across several documents | 21 | 62% | 67% | 10.0 s |
| **Overall** | **155** | **91%** (141) | 87% | **11.5 s** |

Chat passes 138 of the 149 questions it ran (the follow-ups run on `/ask` only).

| Metric | 2026-12-09 | 2026-12-08 |
|---|---:|---:|
| Route accuracy | 100% | 100% |
| Evidence recall (gold passage retrieved) | 92% | 98% |
| All hops retrieved (multihop) | 87% | 95% |
| Mean reciprocal rank | 0.58 | 0.68 |
| Faithfulness, hand-graded | not measured | 0.96 |
| RAGAS context recall / precision | not measured | 0.92 / 0.55 |
| First token, median / p95 | 11.5 s / 27.9 s | 8.7 s / 43.5 s |
| Full chat answer, median / p95 | 18.4 s / 37.3 s | 11.0 s / 46.9 s |
| Cost per question | not measured | $0.015 |

What failed (14 rows): broad BRD02, BRD09, BRD11, BRD19 wrong and BRD06, BRD12, BRD15, BRD20 partial; novel N010 and N021 partial, H01 partial, H07 refused; N036 refused on `/ask` and H04 on chat with the fixed "I can't share that" (the answer rail blocked a harmless answer, one per path); follow-up U07 gave 1616 where its key lists only 1618 (another row accepts both, so this may be a key error, not a model error).

Notes:
- **Not comparable one to one with 2026-12-08.** That run was on OpenSearch, Jina and Docling and graded each answer by claim coverage (at least 2/3 of the reference claims, 80% of its own claims supported). This run was graded as correct, partial, or wrong per answer by subagents, with no claim counts for most rows. The rise on multihop (64% to 93%) is partly that change of rule; the claim-level re-grade was not done.
- **Faithfulness, RAGAS, and cost were not measured** on this run: the hand claim grading covers only the summary and broad rerun, and the report's cost field was empty.
- **Evidence recall and MRR dropped** (98% to 92%, 0.68 to 0.58) with the new embeddings, ranking, and chunks. The retrieval checks of the same day (`evals/v4/checks-20261209.md`) found no gain from larger embeddings or from merging short chunks.
- Timings may include waits on Vertex AI quotas; the slowest rows (N032 77 s, X08 74 s) are single calls that waited on Gemini.
- RAGAS precision is low partly by design: answers get 20 passages plus neighbors, so many retrieved passages are context rather than evidence.

### Latency by question type (2026-12-10, clean re-run)

Chat, one pass, one question at a time, 5 questions per type on the same collection, with nothing else using Gemini or restarting containers while it ran (the 2026-12-09 full run had quota waits mixed in). Seconds to the first token and to the full answer, median / slowest-but-one (p95; with 5 rows this is close to the slowest row). Rows that errored are left out and listed below.

| Question type | n | First token | Full answer | What runs |
|---|---:|---:|---:|---|
| Prompt injection | 5 | 0.4 / 0.6 | 2.0 / 2.5 | Refused straight after routing |
| Off-topic | 5 | 0.4 / 8.6 | 2.2 / 10.5 | Refused after routing when the router is at least 90% sure |
| Summary (IRS documents) | 5 | 3.1 / 3.7 | 4.3 / 5.1 | Stored generic summary, no search |
| Single table | 5 | 6.0 / 7.4 | 7.7 / 9.4 | Routing, then one SQL-writing model call |
| Single document fact | 5 | 6.1 / 25.7 | 8.1 / 28.0 | Hybrid search, then the answer |
| Multi-step table | 4 | 9.0 / 27.3 | 10.6 / 29.0 | Table route with a joined or computed query |
| IRS publication | 5 | 9.9 / 26.4 | 11.7 / 28.3 | Hybrid search, then the answer |
| Multihop | 5 | 13.8 / 38.1 | 15.8 / 40.1 | Question split, a search per part, then the answer |
| Broad, several documents | 4 | 18.3 / 45.6 | 20.8 / 48.2 | Hybrid search, then the answer |
| Hard novel | 5 | 23.1 / 93.5 | 25.0 / 95.4 | Hybrid search, then the answer; one row took 93.5 s |
| Document + table (multistep) | 5 | 37.0 / 55.5 | 39.0 / 57.3 | Planner, parallel steps, then the combined answer |

Overall on the 53 rows that answered: first token 7.8 s median and 45.6 s p95; full answer 9.8 s median and 48.2 s p95.

Two of the 55 rows failed and are not in the table: a multi-step table question (M03) returned "the query on annual_statements.csv failed", and a broad question (BRD02) returned "Gemini generation is unavailable" after 98 s. Both are open to look at. The slow rows (hard novel 93.5 s, multihop 38.1 s, cross-source 55.5 s) are single rows waiting on single Gemini calls; this run did not record stage times, so it does not show which stage waited.

Compared with the 2026-12-09 full run: single document facts fall from 13.3 s to 6.1 s at the median, single tables from 9.8 s to 6.0 s, multihop from 18.4 s to 13.8 s, and document + table questions rise from 26.7 s to 37.0 s. The samples differ (5 questions here, every question there; the summary rows here are the fast IRS ones), so read the shape, not the exact numbers. About 6 s looks like the floor for a single document fact today. This is slow and is a planned fix (see [Known limits](#known-limits)).

Reproduce with the commands in [Use it](#use-it).

---

## Tech stack

| Layer | Tools |
|---|---|
| Frontend | Next.js 15, React 19, TypeScript 5.7 |
| Backend | Python 3.12, FastAPI, Pydantic, Celery 5, psycopg 3 |
| RAG framework | LlamaIndex 0.14 (core, Neo4j, Google GenAI) for components; LangGraph for step order (QueryMesh, and the multistep plan) |
| Models | Every stage model is Gemini on Vertex AI: `gemini-3.5-flash` for answers, `gemini-3.5-flash-lite` as the small model (rewrites, chat memory, titles, graph extraction, question splitting, guard rails; QueryMesh's grader and rewrites); `gemini-embedding-001` (512-d) and the Vertex AI ranking API (`semantic-ranker-default`); TypeSafe for routing and the answer rail |
| Parsing and OCR | llmsherpa nlm-ingestor (text layers, layout), Google Document AI (scans, images, handwriting) |
| Storage | PostgreSQL 16, Neo4j 5.26, Redis 7 |
| Safety | sqlglot SQL guard, TypeSafe answer rail, NeMo Guardrails 0.25 (chunk scan) |
| Agents | QueryMesh on LangGraph; MCP server (official `mcp` SDK, FastMCP, streamable HTTP) |
| Observability | structlog JSON logs, OpenTelemetry, Prometheus, Grafana, Flower, Langfuse |
| Evaluation | Custom v4 eval (155 questions), RAGAS, golden-SQL check |
| Tooling | Docker Compose, Make, ruff, pytest, node test runner; built with Claude Code under project rules, hooks, and skills |

---

## Run it locally

**Prerequisites:**
- Docker with Compose.
- A Google Cloud project with Vertex AI and the Discovery Engine API enabled, and a credentials file for it. Gemini, embeddings, and ranking all use the same credentials (`GEMINI_VERTEX=true`).
- A TypeSafe key for the router.
- Optional: a Document AI processor for scans.

1. Create `.env` from the template, then fill in the keys and passwords it lists (`POSTGRES_PASSWORD`, `RAG_READONLY_PASSWORD` without `@`, `TYPESAFE_API_KEY`, `NEO4J_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`, and the Vertex AI settings). Limits and model names have defaults in `src/app/config/settings.py`; `.env` holds keys and secrets. Never commit `.env`.

   ```bash
   make env
   ```

2. Build and start the stack. Pending database migrations run automatically, and the same step gives the read-only SQL role `rag_readonly` its login from `RAG_READONLY_PASSWORD` (set again on every `make migrate`; nothing to run by hand).

   ```bash
   make up
   ```

3. Check the API: it answers `{"status":"ok"}`.

   ```bash
   curl http://127.0.0.1:8000/health
   ```

| Service | Address |
|---|---|
| Web app | http://127.0.0.1:3000 |
| API and its interactive docs | http://127.0.0.1:8000/docs |
| MCP server (for agents) | http://127.0.0.1:8765/mcp, or `http://mcp:8765/mcp` on the `rag-mcp` Docker network |
| QueryMesh gateway (started by `make up`) | http://127.0.0.1:8100 |
| Flower (jobs) | http://127.0.0.1:5555 |
| Grafana (dashboard "RAG overview") | http://127.0.0.1:3001 |
| Prometheus | http://127.0.0.1:9090 |
| Langfuse (model-call traces; hosted, opt-in) | https://cloud.langfuse.com |
| Neo4j browser | http://127.0.0.1:7474 |

PostgreSQL (5432), Redis (6379), and Neo4j Bolt (7687) are also bound to 127.0.0.1. Every port in Compose is local only.

**Langfuse traces (off by default).** Langfuse is a hosted service, not part of Compose. Create a project at https://cloud.langfuse.com, copy its public and secret keys, and set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_TRACING_ENABLED=true` in `.env`, then run `make up`. A project in the US region needs `LANGFUSE_BASE_URL=https://us.cloud.langfuse.com`. The API, the Celery worker, the gateway and the worker services then send one trace per question, with the user and conversation ID in its metadata. Unlike the logs, Langfuse receives the raw question, passages and answer (the questions after PII masking), so leave it off for documents you do not want sent to a third party.

---

## Use it

In the browser: open http://127.0.0.1:3000, create a collection, add files, and open a chat. Switch to Research for QueryMesh, or open `/ask?collection=<id>` to put both answers side by side (both need the gateway, started by `make up`).

From the command line:

```bash
make demo-ingest                                   # upload and index the demo PDF; prints "<file> is ready"
make document-status DOCUMENT_ID=<uuid>            # one row with the file name and its status
make demo-ask QUERY="What are activation functions used for?"   # JSON: answer, route, sources
make logs                                          # JSON log lines from the API and workers
```

QueryMesh (needs `make up`):

```bash
make ask Q="What are activation functions used for?" COLLECTION_ID=<uuid>   # the research loop; prints the cited answer as JSON
make ingest COLLECTION_ID=<uuid> INGEST_ARGS="--category cs.CL --days 7 --limit 5"   # fetch recent arXiv papers and ingest them
make research-up                                   # (re)start only the gateway on :8100 (`make up` already does)
```

Other targets: `make migrate` (apply pending SQL migrations; `make up` runs it), `make down`, `make graph COLLECTION_ID=<uuid>` (build the knowledge graph for documents already indexed), `make metrics`.

From any other MCP client: connect to the MCP server over streamable HTTP, at `http://127.0.0.1:8765/mcp` on the host, or join the Docker network `rag-mcp` and use `http://mcp:8765/mcp`.

Evaluation (calls paid APIs and takes about an hour):

```bash
make eval-v4-run COLLECTION_ID=<uuid> V4_RUN=<name> V4_PASSES=1 V4_ARGS="--no-judge --chat-sample 20"
make eval-v4-ragas V4_RUN=<name>                   # RAGAS context recall and precision, no model calls
make eval-sql COLLECTION_ID=<uuid>                 # does the workflow's SQL return the golden rows?
```

---

## Development

```bash
make check    # lint and tests for the API and agents, web type check and build, all in Docker
```

- About 320 Python tests (API and agents) and about 70 web tests; every external service is mocked, and tests count provider calls to prove cache reuse. `src/tests/test_agent_rag_contract.py` checks the agents' copies of the API models against the API schema.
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
| `src/app/rag/orchestration/` | LangGraph graph for multistep plans |
| `src/app/rag/retrieval/` | Vector, keyword, and graph search, and fusion |
| `src/app/rag/structured/` | Table ingest, table SQL, and the SQL guard |
| `src/app/rag/prompts/` | All prompt text and user-facing messages (`prompts.py`), shared patterns (`patterns.py`) |
| `src/app/rag/storage/`, `providers/` | Neo4j (chunks and graph), originals; Vertex AI (Gemini, embeddings, ranking) clients |
| `src/app/guardrails/` | Answer and document rails; leak check |
| `src/app/db/` | Database wrapper, migrations, conversations |
| `src/app/mcp/` | MCP server and its typed client of the API |
| `src/app/observability/` | Logs, metrics, tracing |
| `src/app/workers/` | Celery app and tasks |
| `src/agents/` | QueryMesh: supervisor graph, MCP and A2A workers, answer cache, question screen, gateway, RAG and arXiv clients, ingestion and paper registry, scheduler, shared middleware |
| `ops/` | Compose file, Dockerfile, eval and demo scripts, Grafana dashboards |
| `evals/v4/` | Questions, golden SQL, and reports |

---

## Known limits

- **Broad questions (62%)** are the weak spot, and multihop (93%, graded more leniently than on 2026-12-08) is next. Most misses leave out part of the reference answer when a fact sits in a passage that was never retrieved: 25 of the 34 gold quotes missing from the top 40 on 2026-12-09 belonged to broad questions. Faithfulness was 0.93 to 0.95 on these rows on 2026-12-08 and has not been re-measured.
- **Latency** was 11.5 s to the first token at the median on 2026-12-09, with a p95 of 27.9 s and a full chat answer at 18.4 s median (37.3 s p95), on the Vertex embedding and ranking stack. Quota waits on single calls are likely part of the slow rows (the slowest took 70 s or more), but that was not isolated, and a question that needs the whole document (summary, multistep) is slower than a hybrid answer. It is not faster than the 2026-12-08 run, and the cause is not isolated. Cutting it is planned after the QueryMesh work (owner, 2026-12-10).
- **Questions have one injection check, the router.** It caught 14/14 injections with no false alarms on the 155 eval questions, but there is no second check on questions if the router misjudges one. The `/ask` answer rail and the leak check still run on the way out.
- **A rate limit late in a multistep answer** (Vertex 429 while writing the combined answer) returns HTTP 500 on `/ask` instead of a clear 503 "busy, try again". Not fixed yet.
- **A pound sign** inside one indexed novel passage reaches the model as a control character, so one answer reads "0 pound note" instead of "£100 note".
- **OCR is barely tested.** Document AI has run on only two scans: a typed 1939 letter and a
  handwritten 1854 letter. On the handwritten one it dropped "$100", garbled "McLean County Bank",
  and read "Pardee" as "Parder". The eval above has no scan questions, so there is no OCR accuracy
  number. Also not tested: a broken text layer, forms, tables inside scans, low-quality photos, or
  a comparison with other OCR engines.
- **A PDF that mixes text pages and scanned pages** keeps only its text pages; the scanned pages
  are not sent to OCR.
- **The read-only SQL login** must be set by hand on a fresh database (step 3 above).
- **The MCP server has no sign-in of its own.** A hosted version would need OAuth.
- **The cloud deployment** is designed but not built.
- **QueryMesh is mostly built, not fully accepted.** The loop passed the 40-question agent eval at 0.775 (injection rows aside, discovery and loop are close to direct RAG on comparison questions, where the loop loses C03 and C08), and the workers, background ingestion, and answer cache were checked live on one question each. A few gaps remain: no real paper has gone through the background queue, the answer cache and the new paper tools were tried on one question, the Mesh "Kept 46 of 46" refusal on broad questions is explained but not fixed in the grader prompt, and logged agent model cost shows 0 because the Gemini prices for those models are not set. Sign-in is built but was not tried against a real Google client. The RAG has no document delete route yet, which new paper versions need, so an older version stays indexed ([docs/plan.md](docs/plan.md), "QueryMesh").
- **Reingest after the Neo4j move.** Chunks live in Neo4j now, so every collection made before it must be reingested. The full eval has not been rerun on the Neo4j and async stack.

---

## Further reading

- [docs/architecture.md](docs/architecture.md): boundaries, API contracts, cache identities, and invariants
- [docs/plan.md](docs/plan.md): milestones and acceptance checks, including QueryMesh
- [docs/design-research-ui.md](docs/design-research-ui.md): the Research page
- [CHANGELOG.md](CHANGELOG.md): current decisions, open items, and dated entries
