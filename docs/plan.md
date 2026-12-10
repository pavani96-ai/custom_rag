# Document workspace implementation plan

Build a private workspace that ingests documents, answers with verifiable citations, and performs exact calculations over structured data. Start with a working local flow and promote the same containers through Google Cloud staging and production. The [architecture](architecture.md) defines the API contracts, cache identities, and activation rules.

## Repository layout

Paths marked *planned* do not exist yet.

| Path | Responsibility |
|---|---|
| `apps/web/` | Next.js workspace: collection setup and upload page, chat page with citations and the documents panel (charts planned) |
| `src/app/api/` | HTTP app: `main.py` (FastAPI entry point) and `routes.py` (all routes: collections, uploads, search, answers) |
| `src/app/schema/` | Pydantic request, response, and provider payload models (`models.py`) |
| `src/app/config/` | Settings loaded from environment variables and `.env` (`settings.py`) |
| `src/app/workers/` | Celery worker app (`celery_app.py`) |
| `src/app/db/` | PostgreSQL migration runner (`migrate.py`) |
| `src/app/rag/storage/document_storage.py` | Original-file storage adapters (local folder now, cloud later) |
| `src/app/rag/` | Extraction and chunking (`services/ingest_pipeline.py`), indexing and graph build (`ingestion/`), retrieval branches (`retrieval/`), route pipelines (`services/`) |
| `src/app/api/question_router.py`, `src/app/rag/routing/` | Routing only: follow-up rewriter (`rewriter.py`), router (`classifier.py`), search options (`search_scope.py`) |
| `src/app/rag/services/` | Route pipelines: hybrid, sql, summary, multistep; ingest pipeline |
| `src/app/rag/structured/` | Typed tables and child tables at ingest, table cards for search, SQL guard and table SQL |
| `src/app/rag/ingestion/graph_build.py`, `src/app/rag/retrieval/graph_retrieval.py`, `src/app/rag/storage/graph_store.py` | Neo4j knowledge graph: build and retrieval branch |
| `src/app/guardrails/` | TypeSafe answer rail; NeMo document rail; injection scan; leak check (the router checks questions) |
| `src/app/mcp/` | MCP server over the HTTP API (streamable HTTP, `mcp` Compose service; stdio optional) |
| `src/agents/` | QueryMesh research agents (LangGraph); call the API over HTTP only (see "QueryMesh" below) |
| `src/app/utils/` | Chat stream helpers, fingerprints, eval scoring (`eval_answers.py`, `eval_sql.py`) |
| `src/app/workers/tasks.py` | Celery tasks: heartbeat and the per-document indexing job |
| `src/app/rag/storage/chunk_store.py` | Neo4j chunk store: write, count, delete, read, vector and keyword search (sync for the worker, async for the API) |
| `src/app/rag/providers/embedder.py` | Vertex AI embedding client (`providers/reranker.py` is the Vertex AI ranking postprocessor) |
| `src/app/observability/` | `logs.py`, `metrics.py` (metrics, gauges, `llm_usage` cost logging), `tracing.py` (spans, Langfuse, stage timings) |
| `src/app/db/migrations/` | PostgreSQL schema and migrations (run by `db/migrate.py`) |
| `src/tests/` | Unit and integration fixtures, including synthetic PDFs and spreadsheets |
| `evals/` | The v4 dataset and reports (`evals/v4`); runners are in `ops/` (`v4_eval.py`, `ragas_scores.py`, `sql_eval.py`) |
| `ops/` | Docker Compose, the API Dockerfile, Prometheus and Grafana config, eval and backfill scripts; Kubernetes manifests *planned* |
| `infra/terraform/` | *Planned:* cloud resources, with separate staging and production environments |

## 1. Prove the local document workflow

- [x] Scaffold Next.js and FastAPI, package the API and worker as Docker images, and run both with PostgreSQL, OpenSearch, Redis, and local object storage through Compose. Add structlog JSON logging to the API and worker, and run Flower privately in Compose.
- [x] Add migrations for workspaces, collections, documents, jobs, outbox records, artifact metadata, active index pointers, and chat history. Create OpenSearch mappings for chunk text, vectors, and retrieval metadata. Provide a seeded local identity for the development fixture and establish the workspace scope in service interfaces.
- [x] Build the collection setup flow with title, description, instructions, and response preferences. Add multi-file upload with per-file status. Store each original durably, then have the browser automatically call the ingest endpoint with the finalized upload IDs. Show a per-file error if storage fails and queue indexing only for files whose originals are stored.
- [x] Implement `POST /collections/{collection_id}/documents/ingest` and its worker. Record each document with its pinned original, queue first-time indexing, and return HTTP 202 with per-document job IDs for progress tracking. Track document status as `queued`, `processing`, `ready`, or `failed`; only `ready` documents are searchable. Parse two digital PDFs, persist page locations, build stable LlamaIndex node IDs and links, embed chunks, store vectors in OpenSearch, and activate the index.
- [x] Stream a cited answer through the browser using exact scoped retrieval. Persist the turn and build a source viewer that resolves each citation.
- [x] Freeze a small versioned set of independently written questions, reference answers, and expected document and page IDs. Include exact identifiers, a question spanning both PDFs, and an unanswerable question. Record the exact-search baseline before tuning retrieval.
- [x] **Acceptance** — Upload two PDFs and verify that indexing starts automatically. Ask a question that requires both and open both cited pages from the stored originals. Force a storage failure for one file and verify that it has a visible error and no indexing job. Restart the app and worker and reopen chat history and citations. Ask an unanswerable question and verify explicit abstention. Verify that API and worker logs are JSON with request and job IDs, and that Flower shows the ingest task.

## 2. Make ingestion repeatable and private

- [ ] Add production authentication, workspace membership checks, and consistent authorization for uploads, jobs, chat, datasets, and citations.
  - Status: partly built. The API verifies a Google ID token in `Authorization: Bearer` and maps it to a user (`api/google_identity.py`, `api/auth.py`); without a token it acts as the dev user only when `ALLOW_DEV_USER` is on and not in cloud mode. Every collection route calls `authorize_collection` (unknown and unauthorized both return 404; writes need `owner` or `editor`). Not built: sign-in in the web app.
- [ ] Implement resumable Cloud Storage uploads, quota reservations, and pinned object generations. Allow a browser to skip a duplicate upload only when the caller can read an existing source containing those bytes and can add documents to the destination collection. Otherwise use the normal upload and verification flow. Add deletion with reference-aware cleanup.
- [ ] Scope recent-turn Redis memory to the authorized conversation, expire it with a TTL, and rebuild it from committed PostgreSQL messages on a miss. Recheck access before returning history or using cached turns.
  - Status: conversation memory runs from PostgreSQL (`ChatSummaryMemoryBuffer` over `conversation_memory`, reseeded from the transcript). The Redis turn cache is not built; Redis is only the Celery broker.
- [ ] Add `POST /collections/{collection_id}/documents/{document_id}/reingest` and a UI action for reprocessing a stored document, for example after a transcript correction or a chunking change. Read the pinned original by document ID. Persist extraction, enrichment, and embedding cache keys so the worker can reuse valid results. Instrument external dependency calls so tests can count them.
  - Status: partly built. `POST .../reingest` and `POST .../retry` exist, and the chat page's Documents panel has a reindex button. Reingest clears the old chunks and runs the full pipeline again; extraction and embedding caches are not built, so it repeats the provider calls.
- [ ] Implement staged runs, durable outbox dispatch, bounded retries, and fenced activation. Claim each missing artifact with a renewable database lease before calling a provider. Reconcile expired claims and check for committed results before retrying. Reuse provider idempotency keys where supported and record attempts for the crash window between provider success and local commit.
  - Status: the job and outbox row are written in one transaction (`db/jobs.py`); the `artifacts` table and lease columns exist in migration 0001. Not built: the lease protocol, a separate outbox publisher, the reconciler, and fenced activation.
- [ ] Add a collection settings action to migrate embedding profiles. Stage vectors of the target dimensions separately, reconcile uploads, edits, and deletions during the build, then atomically activate the matching query profile and index.
- [ ] **Acceptance** — Repeat the same upload through the browser as an authorized reader and verify zero file bytes transferred. A user with access only to a different collection in the same workspace gets the ordinary upload flow and cannot infer a hash match, link the protected source, or read its contents. Repeat with a second workspace. Reingest an already indexed document and verify zero new embedding calls.
- [ ] **Recovery checks** — Deliver overlapping jobs for the same missing artifact and verify one calculation while the lease is valid. Kill a worker before its provider call and after provider success but before commit. Verify lease recovery, bounded retries, a single published artifact, and observable potentially repeated charges when provider idempotency is unavailable.
- [ ] **Migration and memory checks** — Migrate to different embedding dimensions while uploading, reingesting, and deleting documents. Verify consistent search before and after cutover, preserved IDs for unchanged chunks, and immediate loss of access to deleted sources. Expire a conversation cache, verify follow-up context reloads from PostgreSQL, and test isolation between conversations and users.

## 3. Add production retrieval and document formats

- [ ] Add an OpenSearch BM25 keyword branch alongside the OpenSearch vector branch with shared access filters. Fuse with weighted reciprocal rank fusion (`weighted_fusion`; weight / (`RETRIEVAL_RRF_K` + rank), 2026-12-07) and rerank with Jina. Record candidate IDs before and after reranking.
  - Status: built. The two branches run in parallel under the same filters, and candidate IDs are logged before and after rerank. `reciprocal_rank_fusion` is kept in `rag/retrieval/retrieval.py` only for comparison.
- [ ] Add DOCX, TXT, and Markdown extraction. Add a layout reader and Document AI for printed scans and mixed PDFs. Preserve page and table provenance from structured output.
  - Status: the llmsherpa layout ingestor (2026-12-09, replaces Docling) runs on PDFs, DOCX, PPTX, and HTML; other types use the plain reader. Page and table provenance is recorded on chunks. Document AI is the only OCR: scanned PDFs and images with no text layer go to it whole. Not done: OCR for scanned pages inside a PDF that also has text pages.
- [ ] Add a handwriting option and page selection. Route marked pages to Document AI, preserve confidence and bounding boxes where available, and support corrected transcripts through reingestion.
- [ ] Compare the baseline with question-enriched chunks on the frozen milestone 1 cases, using identical retrieval settings. Add independently labeled scan cases before tuning OCR. Adopt one enrichment only if the held-out benchmark shows a gain worth its cost. Consider parent expansion when missed answers require more section context.
- [ ] Add a summary route for one document at a time. Route `summary` summarizes the document the router names, answering with LlamaIndex `SummaryIndex` + `tree_summarize` over every chunk of the document at question time (2026-12-07; the ingest-time `TreeIndex` was removed). Title the answer with the document name, and say when chunks were left out. Parts are read in document order. Count its LLM calls in tests, record its cost, and note the re-upload limit for chunks indexed before `chunk_index`. Before production, decide whether to cache summaries per question and document.
  - Status: built. The router picks `summary` with its route label (the `whole_document` score was removed on 2026-12-07) and names the document; table files are never summarized. A plain "summarize X" question is served from a stored generic summary per document (`summary_cache.py`, migration 0012; identity = chunk texts + model + `SUMMARY_VERSION`), so caching is decided for generic questions; focused questions still run `tree_summarize` each time. A failed summary returns HTTP 502 (no hybrid fallback). Summary calls are logged in `llm_usage` (stages `summary`, `summary_focus`).
- [ ] **Small-collection full-text mode** (owner's idea, 2026-12-06; planned, not built). When all of a collection's ready documents fit in the model's context window, skip search and rerank and give the answer model every chunk, in document order.
  - Why: retrieval is where multihop and "list everything" questions lose evidence. Whole-document context removes that failure for small collections.
  - Ingestion stays. Chunks are what citations point at, tables still go to SQL, and a collection that grows past the limit falls back to hybrid search with no re-ingest.
  - Gate: `FULLTEXT_MAX_TOKENS` (default 100,000, about 400,000 characters) against the collection's total chunk text, counted at ingest (sum of chunk character lengths, stored per document). Off with `FULLTEXT_ENABLED=false`.
  - Build: in `answer_documents` (`question_router.py`), when the collection fits, load every ready chunk as `CitedPassage`s (reuse `load_all_chunks`) and call the existing `generate_answer`. The structured answer, citation validation and injection wrapping stay unchanged. The router still picks `sql`, `summary` and `multistep` first; only the `hybrid` document step changes. Multistep document steps use it too.
  - Cost control: use Gemini context caching on the document block so repeat questions pay for the cached prefix only. Check the `llama-index-llms-google-genai` cache support before building. Without it, every question resends the full text (about $0.01-0.04 per question at 100k tokens on Flash).
  - Order check: put the stable document text first and the question last, so the cache prefix stays identical between questions.
  - Eval: rerun v4 on the two small collections only (the novel is about 490 chunks, about 400k characters, so it sits at the edge; test it with the limit raised). Compare pass rate, latency and cost per question with hybrid. Keep the mode only if multihop and "list all" items improve without a latency regression.
  - Risks: long-context models drop details in the middle of a very long prompt, citations can point at the wrong chunk when many are near-duplicates, and latency rises with prompt size. The eval decides.
- [ ] Route every question (`/ask` and chat) with one router call to exactly one of `hybrid` (document search), `sql` (one table), `summary` (one whole document), or `multistep` (plan-and-execute over tables, documents, or both). Fall back to `hybrid` on any unknown or failed route, and return the route in the `/ask` response. Measure route accuracy on a labeled eval set.
  - Status: built (2026-12-04). Since 2026-12-07 an unknown route still falls back to `hybrid`, but a failed table query, plan, or summary returns HTTP 502 instead (owner's decision). Router check on the demo collection: 14 of 15 routes as expected. Route accuracy is measured by the v4 eval, which records each answer's route.
- [ ] Graph RAG (owner lifted the deferral, 2026-12-06; no `graph` route): Neo4j holds the knowledge graph only; chunks, vectors, BM25 and tables stay in OpenSearch and PostgreSQL.
  - Status: built and committed, pilot on the v4 novel only. The trial `broad` route over collection-wide community reports was removed on 2026-12-08 (owner); broad questions use plain `hybrid` search (spread search was removed on 2026-12-09, owner). Ingest-time graph build (`rag/ingestion/graph_build.py`: small-model entity paths, entity names embedded, chunk-to-entity links, identity cache, `GRAPH_ENABLED`, `make graph`). Graph is a third branch in `fused_search` (`RETRIEVAL_GRAPH_WEIGHT` 0 = off; the router's `multihop` flag uses `RETRIEVAL_GRAPH_MULTIHOP_WEIGHT` and more candidates). Per-document community summaries and GraphRAG global search over them were removed on 2026-12-07 (unused).
  - Eval so far: novel_multihop 20/28 (71%, was 36%), novel_hard 9/10; summary 3/7, equal to the fixed tree, with lower claim coverage (0.62 vs 0.78). Multihop latency p50 16-22 s is over the 9.3 s budget. No graph-off control yet.
  - Next: graph-off control; fewer or timed parallel map calls (Vertex 504s); add the document's last chunks to the merge step; graphs for the IRS PDF and CSV; similarity cutoff for seed entities; later, decide on replacing OpenSearch with Neo4j.
- [ ] Add a bounded vision path for retrieved charts or ambiguous handwriting. Trial ColPali only if visual pages frequently miss candidate retrieval.
- [ ] Set a latency budget for `/ask` and chat, with first token under 2 seconds. Log timings for query embedding, vector and keyword search, rerank, prompt build, first token, and generation, under one request ID. Run the vector and keyword branches in parallel. Cap output tokens. Cache query embeddings. Route simple questions to a smaller model only if the frozen cases hold. Stream `/ask` as chat already does. Test a semantic cache for repeat questions only after the stage timings show it helps.
  - Status: partly done. Chat logs retrieval and first-token times, and every traced stage (`timed_stage`) is logged and recorded as a histogram, including vector search, BM25, rerank, generation, and route decision. The vector and BM25 branches run in parallel, summary trees use `use_async`, and table answers make one model call. In chat, the final call of summary and multistep answers streams (not yet timed against the live UI). Not done: output-token caps, the query-embedding cache, and routing simple questions to a smaller model. `/ask` is not streamed, so its first-token time is not measured.

- [ ] **Acceptance** — Answer a question requiring a digital and scanned PDF. Test a mixed PDF, a broken text layer, and handwritten entries on a printed form. Verify citations, names and numbers, and abstention for unreadable details. Report dense, hybrid, and reranked evidence recall separately. Ask a summary question across both documents and verify that hybrid evidence answers it. Verify that graph evidence is added only when the sufficiency check fails (deferred with Graph RAG). Ask a specific fact question and verify that candidate IDs from each branch are recorded before and after reranking.
- [ ] **Cache check** — Ingest a new scanned fixture using a profile with question enrichment enabled. Assert that the first run invokes OCR, enrichment, and embedding. Restart the API and workers, reingest with the identical profile, and assert zero additional calls to each stage with the expected citations still retrievable.

## 4. Compute exact spreadsheet answers

- [ ] Parse CSV and XLSX into versioned typed tables with dataset schema, units, source rows, and import warnings. Add dataset descriptions to scoped retrieval.
  - Status: CSV, XLSX, XLS, and JSON are parsed into typed `dataset_tables` (migration `0007`, `rag/structured/table_ingest.py`), with child tables for nested list and record cells. Each sheet gets a table card in the search index (columns, types, value lists, sample rows; never the rows), which serves as the dataset description in scoped retrieval (2026-12-07). Not built: dataset versioning, units or currency.
- [ ] Pin the analysis request, SQL execution, chart, and citations to one authorized dataset version. Validate aggregates, filters, groups, and period comparisons and translate them to bounded read-only SQL. Preserve duplicates unless the request defines a deduplication rule. Count missing numeric cells separately and preserve zeroes. Ask for clarification before aggregating mixed currencies. Flag missing or known-stale formula values and request a recalculated value before computing an affected result.
  - Status (2026-12-05): table questions run model-written SQL on PostgreSQL, checked by a sqlglot guard and run under a per-collection read-only role with bound parameters, a time limit, and a row cap (CLAUDE.md). Model-written SQL is the accepted design. Since 2026-12-07 a failed table query returns HTTP 502 instead of a document-search answer. Not done: dataset version pinning, and the missing-value, currency, and formula rules.
- [ ] Return computed results with provenance and filters. Render charts from the computed data. Add a combined path that uses computed results to find explanatory passages.
  - Status: the combined path is the `multistep` route (plan-and-execute; table values feed later steps as SQL parameters). Not done: provenance, applied filters, and charts in the response.
- [ ] **Acceptance** — Calculate monthly spend by department and identify the largest month-over-month increase. Verify exact amounts, the displayed chart, and citation provenance. Cover missing values, duplicates, ambiguous periods, mixed currencies, and cross-workspace access. Ask a mixed question and verify independent citations for the calculation and explanation.
- [ ] Reingest a changed workbook while an analysis is running and verify its result, chart, and source rows all refer to the pinned version. Test an all-blank group, a group containing an explicit zero, duplicate rows, and formulas with missing or known-stale values. Verify missing-value counts and that the system withholds the affected result when a required formula is unusable.

## 5. Measure quality and diagnose failures

- [ ] Expand the versioned milestone 1 and 3 fixtures with handwriting, visual evidence, and multi-format questions. Preserve earlier baselines, record reference answers and expected source IDs, and report results by document type.
  - Status: the v2 retailer set and v3 SQL gold were removed on 2026-12-08 (owner); `evals/v4` (155 questions: novel, finance tables, papers, scans, safety) replaces them.
- [ ] Add a small Ragas CI run and a scheduled full run. Pin models and experiment settings, establish a human-reviewed baseline, and publish results per document slice. Keep deterministic citation and numeric tests in the regular suite.
  - Status: `make eval-v4-run` scores the v4 set with deterministic checks plus subagent grading, and `make eval-v4-ragas` adds RAGAS context recall and precision with no model calls (the old `make eval-run` was removed on 2026-12-08). Not done: the CI run, the scheduled run, and a reviewed baseline.
- [ ] Add Prometheus scraping and Grafana dashboards for API and workers, covering request, error, latency, queue age, retry, and cache-hit metrics. Keep Flower private. Add OpenTelemetry tracing with trace IDs attached to structlog output. Add Langfuse for LLM and retrieval traces with raw question, passage, and answer text (owner's decision, 2026-12-05; credentials and embeddings excluded).
  - Status: metrics are built. OpenTelemetry instruments in `observability/metrics.py` export to Prometheus when `APP_MODE=local` (API on port 9464, each worker child on 9464 plus its pool index) and to Cloud Monitoring otherwise. Prometheus and Grafana run in Compose; the dashboard is `ops/grafana/dashboards/rag-overview.json`. Scrape-time gauges cover queue depth, documents by status, and index freshness. Langfuse tracing is built and opt-in (`LANGFUSE_TRACING_ENABLED`; `observability/tracing.py`), and every model call is logged as `llm_usage` with tokens and cost. Not built: the Cloud Monitoring path has not run against GCP, embedding cache hit rate, embedding drift, and feedback signals. OpenTelemetry tracing and structured logs also exist (`observability/tracing.py`, `observability/logs.py`).
- [ ] **Acceptance** — Force an ingestion failure and follow it from the UI job state to worker and API telemetry. Verify that Grafana displays application and span-derived metrics, including cache hits. Inspect hosted traces for private data and demonstrate how evaluation identifies extraction, retrieval, and answer failures.

## 6. Deploy and verify on Google Cloud

Status: not started. There is no `infra/terraform/` or Kubernetes manifests yet. The code already has the cloud seams: `APP_MODE=cloud` (`Settings.is_cloud`), a Cloud Storage adapter, Vertex AI for Gemini (`GEMINI_VERTEX`), and Cloud Monitoring export for metrics.

- [ ] Use Terraform to provision VPC, GKE, Cloud SQL for PostgreSQL, separate Redis broker and cache capacity, private buckets, Artifact Registry, Secret Manager, workload identities, and alert policies. Keep state remote and environments separate.
- [ ] Add deployment manifests for UI, API, Celery workers, outbox publisher and reconciler, collector, and Flower. Set `APP_MODE=cloud` on GKE and configure OpenTelemetry export to Cloud Monitoring, Cloud Logging, and Cloud Trace. Define Cloud Monitoring alerts for queue age, worker loss, API errors, and saturation. Configure resource limits, readiness, graceful job shutdown, and private operational access.
- [ ] Deploy private Neo4j on GKE with persistent disks and backups. Verify that restoring a backup preserves retrieval and citations.
- [ ] Configure a Google Cloud Application Load Balancer to route HTTPS traffic to healthy Next.js and FastAPI replicas on GKE. Configure horizontal scaling for the web and API deployments and scale Celery workers independently with ingestion demand.
- [ ] Configure CI/CD to build immutable images, run tests and evaluation, review Terraform plans, run migrations, and deploy staging before production. Document compatibility requirements for schema changes and rollback.
- [ ] **Acceptance** — In staging, exercise upload, reingestion, handwriting, cited chat, spreadsheet analysis, and telemetry from the browser. Verify that a test request produces metrics in Cloud Monitoring, correlated logs in Cloud Logging, and spans in Cloud Trace. Verify a backup restore, rehearse rollback, and load-test chat and ingestion together. Verify that the load balancer serves traffic across healthy replicas and that chat follow-ups still resolve when routed to a different API replica. Promote the verified build to production and run a synthetic smoke test.

## 7. Expand supported sources

- [ ] Add PPTX and expand table or layout extraction based on evaluation. Add URL ingestion with public URL restrictions, redirect and destination validation, limits, and source tracking.
  - Status: PPTX, DOCX, HTML, EPUB, Markdown, TXT, and images are accepted (`ALLOWED_EXTENSIONS`) and parsed by the layout ingestor or the plain reader. A web link is fetched and ingested through `POST /collections/{id}/uploads/link`.
- [ ] Add Google Drive, OneDrive, and SharePoint connectors. Specify whether each flow imports a snapshot or synchronizes changes. Test token expiry, source deletion, and authorization revocation for synchronized files.
- [ ] **Acceptance** — Import each supported source, show provenance, and confirm edits or access changes propagate according to the selected connector behavior.

## QueryMesh: arXiv research assistant (owner, 2026-12-08: built in this repo)

QueryMesh is a LangGraph supervisor with five workers (discovery, ingestion, retrieval, grader, synthesizer), tools through FastMCP, and A2A peer delegation. It started as a separate repo (`pavani96-ai/querymesh`, kept as reference with PR #2 and `feat/m2-arxiv-ingestion`) and moved here on 2026-12-08. Owner's decisions that day replace its first plan: everything stays on GCP (GKE, Terraform, Vertex AI Gemini; the AWS EKS, Bedrock, and cross-cloud auth plan is dropped), the daily arXiv fetch runs on Celery beat (not Airflow), and the agents call the RAG over its HTTP API only. Contracts and rules: [architecture.md](architecture.md), "QueryMesh agents".

### Agents

| # | Agent | Job | MCP tools |
|---|---|---|---|
| 0 | Supervisor | Classifies the question, plans which workers run, enforces step, time, and cost caps, returns the final answer | none (delegates) |
| 1 | Discovery | Searches the live arXiv API for papers on the topic that are not yet ingested | `search_arxiv(query, category, since)`, `get_paper(arxiv_id)` |
| 2 | Ingestion | Downloads a paper's PDF, uploads it to the RAG collection, queues indexing, waits for the job; keeps a registry `arxiv_id + version → document_id` so a paper is never ingested twice | `ingest_paper(arxiv_id)`, `ingest_status(arxiv_id)` |
| 3 | Retrieval | Adapter over the RAG HTTP API (`search`, `ask`, `documents`) | `search(question, k)`, `ask(question)`, `list_papers()` |
| 4 | Grader | Scores each passage with a small model and a JSON schema, then decides `enough`, `rewrite`, or `discover` | `grade_passages`, `rewrite_query` |
| 5 | Synthesizer | Writes the answer from passages that passed grading, cites each claim by passage ID, rejects any citation not in state | `write_answer`, `check_citations` |

### Question flow

```
question ─► cache? ──hit──► answer
              │ miss
              ▼
         Supervisor ── simple lookup ──► Retrieval.ask ─────────────────────► answer
              │ research question
              ▼
     Retrieval.search ─► Grader ── enough ──► Synthesizer ─► citation check ─► answer
              ▲             │ rewrite (≤ 2)
              └─────────────┤
                            │ discover (≤ 1)
                            ▼  A2A peer delegation, no supervisor hop
                     Discovery ─► Ingestion ─► Retrieval.search ─► Grader
```

- Simple lookups go straight to `ask`: the RAG already routes, retrieves, and cites, so a second answer would only add cost.
- Research questions run the graded loop on raw passages (`search`), never `ask`, so one question never pays for two answers.
- Caps (settings): rewrites 2, discovery 1, new papers 5 per question, `AGENT_MAX_STEPS` 14 (12 was too tight once discovery was added: two rewrites and one discovery take 12 steps before the answer), `AGENT_MAX_TOOL_CALLS` 20, `AGENT_MAX_COST_USD` 0.50. When a cap is hit, answer with what passed grading and say what is missing.

### Shared state

`MeshState` in `src/agents/state.py`. Built: `question`, `collection_id`, `trace_id`, `passages`, `answer` (`CitedAnswer`), `steps`, `tool_calls`, `cost_usd`. Planned, added with their milestone: `user_id`, `route` (`lookup` or `research`), `queries` (original + rewrites), `grades`, `decision` (`enough`, `rewrite`, `discover`), `new_papers`. Every field is a Pydantic model or a primitive.

### Milestones

1. **Retrieval adapter + first graph (done in the QueryMesh repo; ported 2026-12-08).**
   - [x] Typed async RAG client with timeouts, 429/503 retries with `Retry-After`, `X-Request-ID` and `traceparent`; models mirrored and checked by the contract test.
   - [x] Auth: no token locally, Google ID token in cloud mode.
   - [x] Shared middleware: caps, retries, `guarded_node` with span and timing.
   - [x] Graph retrieve → cite; `make ask`.
   - **Done (QueryMesh repo, 2026-12-08):** a question on the local `eval-v4 clean` collection returned 3 cited passages, and the API logged the request ID on all 7 stages. Not rerun since the merge.
2. **arXiv ingestion.**
   - [x] Discovery's arXiv client: Atom feed parsed with defusedxml, sorted by last update, paging stops at the window, limit, or total; one call per 3 s; PDFs fetched by versioned ID, size-capped, checked for `%PDF-`. Not yet a worker agent.
   - [x] RAG client ingestion calls: `upload_pdf`, `ingest`, `get_job`, `reingest`.
   - [ ] Ingestion agent: upload, ingest, poll the job until `succeeded` or `failed`. **Built 2026-12-09, not accepted:** `agents/ingestion.py` (also reports `duplicate` and `timeout`), tests over a mocked RAG; no live run yet.
   - [ ] Registry table `agents.papers(arxiv_id, version, collection_id, rag_document_id, status, error, ingested_at)`, unique on `(arxiv_id, version)` (owner, 2026-12-09: its own schema and role, an accepted exception to "all SQL through `Db`"). **Built 2026-12-09, not accepted:** migration 0014 creates schema `agents` and the NOLOGIN role `agents_rw`; `agents/registry.py` connects with the database login and runs `SET ROLE agents_rw`; a newer ingested version marks older rows `superseded` (the old document is not deleted: the API has no delete route for it). Not run against a live database yet.
   - [ ] Celery beat task `arxiv_daily`: fetch new papers for `ARXIV_CATEGORIES`, ingest each, report counts. First corpus: cs.CL, last 90 days, capped by `MAX_PAPERS_PER_RUN`; the arXiv collection runs with `GRAPH_ENABLED=false` until the milestone 3 eval shows the graph helps. **Built 2026-12-09, not accepted:** `agents/scheduler.py` (own Celery app, beat at `ARXIV_DAILY_HOUR_UTC`) and Compose service `arxiv-daily` (profile `agents`); `make ingest` and the task share `ingest_cli.run`, which skips papers the registry holds and records every outcome. Tests use a fake registry; no live run yet.
   - **Done when:** two runs in a row ingest new papers once each, and a failed PDF shows in the registry with its error.
3. **Agentic RAG loop + eval.** Grader (small Gemini model, JSON schema, Pydantic), synthesizer with citation checks, the loop as LangGraph conditional edges with a Postgres checkpointer (it stores run state, where a run is in its loop, not chat memory). Eval: 40 fixed arXiv questions (lookup, multi-paper comparison, not in the corpus, injection) reporting pass rate, paper recall, citation validity, steps, latency, and cost. Compare `ask` only, the graded loop, and the loop with discovery. **Done when:** the loop beats `ask`-only on pass rate at no more than twice the cost.
   - **Built 2026-12-09, not accepted:** `agents/research.py` (retrieve → grade → rewrite ≤ `AGENT_MAX_REWRITES` → write), `grading.py`, `synthesis.py` (citation check: a marker that is not a kept passage withholds the answer), `llm/` (Gemini client, one JSON reply validated by Pydantic, cost into state), tests in `test_agent_research.py` with a scripted model. A cap or the recursion limit answers with the passages that passed grading. `make ask` runs it. **Discovery in the loop (built 2026-12-10, not accepted):** `agents/discover.py` (`Discovery`, `discover_papers`: search arXiv by the keywords a small-model call writes, drop papers the registry holds, ingest at most `AGENT_MAX_NEW_PAPERS` through the ingestion worker, record every outcome), `ArxivClient.search_papers` (relevance order, one request, safe words only, scoped to `ARXIV_CATEGORIES`), a `new_papers` flag on the grader's reply, and a `discover` node after the grade that is chosen at most `AGENT_MAX_DISCOVERIES` times per question and then returns to retrieve (no new papers: a rewrite instead). Tests in `test_agent_discovery.py`. **Not built:** the Postgres checkpointer (owner's decision pending, see the `langgraph` skill), the 40-question eval, and `agent-eval` runs; Compose's `agents` service now has the Gemini settings and credentials but the loop has not run against live Gemini.
4. **Supervisor, FastMCP, and A2A.** Supervisor classifies `lookup` vs `research`. Each worker runs a FastMCP server (streamable HTTP; `MCP_TRANSPORT=sse` available) and serves an A2A card at `/.well-known/agent-card.json`; workers are found from a registry defined once in settings. Peer delegation Grader → Discovery → Ingestion carries the trace ID and the remaining step budget. The retrieval tools can reuse `src/app/mcp`. **Done when:** one research question visits at least 3 agents, including one peer delegation, as one trace.
5. **Cache and observability.** Exact-match answer cache in Redis (identity in architecture.md; the original spec named Upstash, not decided since the move); spans on every node, tool call, A2A hop, and RAG call; `llm_usage` and Langfuse for every model call. **Done when:** a repeated question is at least 100× faster, its span is marked `cache.hit=true`, and the first one's cost is visible.
6. **Interfaces.** One web app (`apps/web`) serves both the document RAG and the arXiv assistant (owner, 2026-12-09: Gradio and Telegram dropped). Gateway `POST /query/stream` (SSE) emits the same events as RAG chat (`conversation`, `status`, `delta`, `done`, `error`; `status` carries progress such as "Grading passages" or "Fetching new papers"), so the web app reuses `lib/chat-stream.ts` and citation rendering; the chat page gets a "Research" mode next to "Documents". Conversation history is reused from the RAG (`conversation_id`); QueryMesh stores none (owner, 2026-12-09). Open: the research path calls `/search`, which neither rewrites follow-ups nor saves turns, so this milestone needs RAG routes to rewrite a follow-up against a conversation and to save an agent-written turn (scope them here). **Done when:** a research question asked in the web app streams progress and a cited answer, and the turn shows in the conversation list. **Built 2026-12-09, not accepted:** the design is [design-research-ui.md](design-research-ui.md); `agents/gateway.py` serves `POST /query/stream` (events `status`, `done`, `error`; Compose service `gateway`, `make research-up`); the web app has a Research page (`apps/web/app/research/`) with a mode switch next to Documents, a step timeline, and the shared answer text and source panel. **Not built:** saved turns and follow-up rewriting (the open RAG routes above), sign-in, and a live run against Gemini.
7. **Security.** JWT on the gateway (the same sign-in as the RAG API), short-lived service tokens per agent, per-user rate limits and output caps. **Done when:** unauthenticated calls get 401, a forged agent token is refused, and the injection eval rows are blocked.
8. **GKE deployment.** Shares milestone 6 above (Terraform, GKE, Artifact Registry, Secret Manager, Workload Identity): agent workloads with probes and resource requests, HPA on the gateway and retrieval, the agent service account as an editor of the arXiv collection. **Done when:** a merged PR deploys, and a question through the load balancer is answered with passages from the RAG.
9. **Hardening.** Timeouts and retries on every external call, a circuit breaker on the RAG client, a 50-question load test with p95 recorded, alerts on error rate, RAG latency, cost per hour, and failed beat runs.

### Risks

- Ingestion cost at arXiv scale (embedding, and graph extraction if on): one category and a per-run cap first; watch `llm_usage`.
- Contract drift between the agents' model copies and the API: caught by the contract test in `make check`.

## RAG on LangGraph and an async request path (owner, 2026-12-09)

Decisions: LlamaIndex supplies the components (retrievers, reranker, `SummaryIndex`, LLM calls) and LangGraph orders the steps, in the RAG as well as in QueryMesh. The request path is async only, with no threads of ours (`asyncio` tasks, no `to_thread`, `run_in_executor`, or `ThreadPoolExecutor`). The Celery ingestion worker stays a sync process with the sync `Db`. Chat memory stays in the RAG tables; the RAG has no checkpointer. Behavior must not change: same answers, routes, status texts, 502/503 rules, SSE events, and `llm_usage` stages. Design: [architecture.md](architecture.md), "Orchestration and the async request path".

Stages (each ends with tests green; the checkboxes stay unchecked until its checks pass):

- [x] **0. Housekeeping.** Docs record these decisions; stale DuckDB comment removed from `requirements.txt` (DuckDB is not used: table SQL runs on PostgreSQL).
- [ ] **1. Foundations.** Built: `AsyncDb`, `Embedder.aembed`, `ajson_chat`, `astream_text`, `awith_backoff`, `open_decision_client` (async TypeSafe), `AsyncVertexRerank` (was `AsyncJinaRerank`) (`RERANK_TIMEOUT_S`; the old rerank call had no timeout), `async_search_client` and `build_async_vector_store`. Not built: an async Neo4j reader (LlamaIndex's `aget`/`astructured_query` call the sync driver, so the graph branch needs `neo4j.AsyncGraphDatabase`; built with stage 2). LlamaIndex's default `apostprocess_nodes` runs the sync method with `asyncio.to_thread`, so every postprocessor on the request path (rerank, `NeighborPostprocessor`) must override `_apostprocess_nodes`; `SummaryIndex` + `tree_summarize` must use the async response methods, not `use_async=True` from sync code.
- [ ] **2. Retrieval and pipelines.** `fused_search` with `asyncio.gather`; hybrid, sql, and summary pipelines; table queries; router and rewriter; conversation, collection, user, and memory queries.
- [ ] **3. Graphs and routes.** Async multistep graph (plan → schedule ⇄ run_step → synthesize) and router graph in `rag/orchestration/`; `question_router.py`, `answer_pipeline.py`, and all routes `async def`; async chat streams; ID-token verification, storage, and queue-depth gauge without blocking calls (the one accepted blocking call is the Celery `.delay()` publish).
- [ ] **4. Enforce and prove.** Ruff `ASYNC` rules as errors; a test that no thread offload appears in the request path; `make check`; an eval rerun on `/ask` and the chat sample (`V4_PASSES=1`, `--no-judge`) with the same answers and routes.

**Done when:** `make check` passes, two independent plan steps overlap on one event loop, `PLAN_MAX_PARALLEL_STEPS=1` runs steps one at a time, a client disconnect cancels a chat stream, and the eval rerun matches the last run.

## Neo4j as the one search store (owner, 2026-12-09)

Decision: drop OpenSearch. Neo4j (5.26, already in Compose for the graph) stores the chunks and answers vector, keyword, and graph search; PostgreSQL still holds everything relational. This runs **before** the async stages, so the async work uses the Neo4j async driver and no async OpenSearch code is written.

Design:
- One `Chunk` node per chunk (the same node the graph links entities to with `MENTIONS`): `id`, `text`, `embedding`, `collection_id`, `source_document_id`, `chunk_index`, `page`, `filename`, `document_title`, `section_kind`, `injection_risk`, and the other chunk metadata. A vector index (cosine, `EMBEDDING_DIMENSION`) on `embedding` and a full-text index (Lucene BM25) on `text`.
- `rag/storage/chunk_store.py` replaces `vectorstore.py`, `keyword.py`'s search, and the OpenSearch clients: write, count, delete, read all chunks of a document, read neighbors by position, vector search, keyword search, with a sync class for the worker and an async class for the API, sharing the Cypher text.
- Neo4j 5.26 vector and full-text queries take the top-k first and filter after (no pre-filter). A scoped search therefore asks for more than it needs and doubles the request until enough chunks pass the filter or `CHUNK_SEARCH_MAX_CANDIDATES` is reached (owner accepted, 2026-12-09; measure the misses in the eval rerun).
- Keyword text from a user is escaped before it reaches the Lucene query. Every Cypher statement is parameterized.
- Graph build reads the document's chunks from Neo4j and links entities to the existing chunk nodes. Table cards are chunks like any other.
- Removed: `opensearch-py`, `llama-index-vector-stores-opensearch`, the `opensearch` Compose service and volume, the `OPENSEARCH_*` settings, the OpenSearch ops scripts' client code, and the Terraform and docs mentions.
- Existing indexed documents must be indexed again (reingest) and the evals rerun; the stored table data and conversations are untouched.

Status (2026-12-09): the code for N1 to N4 is written and the unit tests pass (200 tests, fakes only). No stage is checked because the acceptance checks need a live Neo4j and `make check` in Docker, neither of which has run yet. Open risks: every Cypher statement is untested against a real server; the entity vector index (LlamaIndex's `entity` index) may have been created with another dimension than the 512-d embeddings (check with `SHOW INDEXES`); the oversampling loop's misses are unmeasured.

Stages (each ends with tests green):

- [ ] **N1. Chunk store.** `chunk_store.py` (sync and async), index creation, settings, unit tests with a fake driver.
- [ ] **N2. Ingestion.** `indexing.py`, `graph_build.py`, `tasks.py`, ops scripts on the chunk store.
- [ ] **N3. Search.** Vector, keyword, and graph branches, neighbors, summary reads, and `upload_pipeline` on the chunk store (request path still sync until the async stages).
- [ ] **N4. Remove OpenSearch.** Dependencies, Compose, Terraform, settings, tests, docs, architecture diagram text.
- [ ] **N5. Prove.** Reingest the eval collections, rerun the evals (`V4_PASSES=1`, `--no-judge`), compare recall and routes with the last run.

## Built outside the milestones

These were added at the owner's request and are documented in [architecture.md](architecture.md).

- Prompt-injection guard rails with NeMo Guardrails: question rail, `/ask` answer rail, ingest-time document scan, deterministic leak check (2026-12-06). The question rail was replaced by the router's injection choice (2026-12-08).
- MCP server (`src/app/mcp/`) that exposes search, ask, list, and ingest tools through the HTTP API: stdio for Claude Code (2026-12-07), then streamable HTTP for QueryMesh as the `mcp` Compose service (2026-12-08).
- Golden-SQL eval (`make eval-sql`) and the v4 eval (`make eval-v4-run`, novel + finance + scans) with an LLM judge and token and cost reports.
