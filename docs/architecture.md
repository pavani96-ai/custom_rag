# Document workspace architecture

## Product scope

A workspace contains private document collections. The UI may call a saved collection configuration a custom agent. It stores a name, description, instructions, sources, and preferences for tone, structure, and presentation. The application runs fixed workflows for document answers, structured calculations, and questions that need both. The Next.js workspace has its own design with setup, sources, settings, and chat views.

## Components

| Component | Responsibility |
|---|---|
| Next.js | Collection setup, direct upload, file and job status, chat streaming, source viewer, and charts |
| FastAPI | Authentication, authorization, upload and job APIs, retrieval, analysis, and streaming |
| Celery | Extraction, OCR, enrichment, embedding, reingestion, and cleanup |
| LlamaIndex | Orchestration framework: linked nodes, retrieval, reranking calls, context assembly, and answer generation (Gemini via `GoogleGenAI`). Provider clients such as Jina and OpenSearch stay native so their settings can be changed directly. |
| PostgreSQL | Workspaces, memberships, collections, document and artifact metadata, job and outbox state, chat history, structured datasets, and active index pointers |
| OpenSearch | Searchable chunks, embeddings, keyword indexes, and retrieval metadata |
| Redis | Recent conversation turns with a TTL, other short-lived caches, and rate limits, with a separate Celery broker in production |
| Cloud Storage | Private, durable raw files and versioned extraction artifacts |
| Vertex AI | Initial generation and embedding provider behind separate application interfaces |
| Google Document AI | Handwriting OCR and an approved fallback for difficult printed scans |
| GKE | Runs versioned Docker images for the application, workers, and operational services |
| DuckDB | Fresh, locked, in-memory copy of one dataset table per table question, so model-written SELECT statements never touch PostgreSQL |
| structlog | Structured JSON logs from FastAPI and Celery, with request, job, and conversation IDs |
| Flower | Private Celery dashboard for workers, queues, tasks, and retries |
| Prometheus and Grafana | Metrics and dashboards. Local first, then on GKE |

Use Docker Compose locally, with a local object-storage adapter for automated tests and optional access to a development bucket for integration tests. Production uses Cloud SQL, Memorystore, Cloud Storage, Secret Manager, Artifact Registry, and GKE with workload identity. Run OpenSearch as a private stateful workload on GKE with persistent disks and snapshot backups. Terraform owns cloud infrastructure. Kubernetes manifests own application deployment and health checks.

A Google Cloud Application Load Balancer routes HTTPS traffic to healthy Next.js and FastAPI replicas on GKE. Scale the web and API deployments horizontally and independently. API replicas share conversation state through PostgreSQL and Redis so follow-up requests can reach any healthy replica. Celery workers consume from Redis and scale independently with ingestion demand. Browser uploads continue directly to Cloud Storage.

## Code layout

The API lives in `src/app/`. Each folder owns one concern:

| Folder | Owns |
|---|---|
| `api/` | FastAPI entry point (`main.py`), HTTP route handlers (`routes.py`), the identity seam and collection and workspace authorization (`auth.py`: `current_user_id` returns the dev user until token verification lands), the answer pipeline (`answer_pipeline.py`: search, rerank, cited answers, streamed chat), and the upload pipeline (`upload_pipeline.py`) |
| `rag/` | Extraction, chunking, and indexing; `rag/retrieval/retrieval.py` holds scoped search, rank fusion, and reranking steps; `rag/prompts/prompts.py` holds all prompt text and the answer-style rules; `rag/providers/embedder.py` holds the Jina embedding client |
| `api/question_router.py`, `rag/routing/` | The follow-up rewriter (`rewriter.py`), the router (`classifier.py`), the summary route (`summary.py`), and plan-and-execute (`planner.py`, `executor.py`) |
| `rag/structured/` | Table parsing at ingest (`parse.py`, `ingest.py`), read-only loading (`query.py`), the DuckDB copy (`duck_tables.py`), table SQL (`sql_query.py`), and table facts for summaries (`profile.py`) |
| `evals/` (in `src/app/evals/`), `utils/eval_checks.py` | Pure scoring of retrieval results against expected pages, and deterministic answer checks (route, expected values, not-found answers) used by `ops/rag_eval.py` |
| `rag/storage/vectorstore.py` | Chunk index on OpenSearch: LlamaIndex's vector store wrapper on the native `opensearch-py` client, plus chunk counts |
| `schema/` | Every Pydantic request, response, and provider payload model (`models.py`) |
| `config/` | Settings read from environment variables and `.env`, including `Settings.is_cloud` |
| `workers/` | Celery worker app (`celery_app.py`) and the queue side of ingestion: recording a stored original as a job and sending it to Celery (`ingest.py`) |
| `db/` | PostgreSQL migration runner, the per-request connection dependency (`db/connection.py`), and queries for collections (`db/collections.py`) and conversations (`db/conversations.py`) |
| `exception_handling/` | Domain exceptions shared by storage, providers, search, and ingest (`exceptions.py`); routes map them to HTTP responses |
| `rag/storage/document_storage.py` | Original-file storage: upload validation, stored-original keys, local and Cloud Storage adapters, and the `get_storage` dependency |
| `observability/` | Structured JSON logging |
| `api/main.py` request IDs | Accept only letters, digits, `-`, and `_` up to 64 characters; otherwise generate one |

## Upload and indexing API

A new upload starts indexing as part of the same user action. After the original is durably stored and the upload is finalized, the browser automatically calls the ingest endpoint. FastAPI records the document with its pinned source and queues a job. The worker extracts text, chunks it, generates embeddings, and stores the vectors in the index. FastAPI validates file type, size, and malware status before the upload is finalized. The browser shows per-file job progress. A file whose original could not be stored is reported as failed before any indexing job is queued. Before queuing, FastAPI looks for an unfailed document in the same collection with the same SHA-256. If one exists, it returns that document and job with status `duplicate` and queues nothing, so repeated uploads never add duplicate chunks. Failed documents do not match, so a retry indexes again.

Document status moves through `queued`, `processing`, then `ready` or `failed`. Only `ready` documents are searchable. A failed job records a safe error for the file registry.

Reingestion is a separate action for an existing document, such as after a transcript correction or a change to chunking settings. It reads the recorded original from storage and reuses processing results that are still valid.

| Operation | Contract |
|---|---|
| Upload initialization | Browser sends size and SHA-256. Require write access to the destination collection. Offer reuse only for a verified match the caller can currently read in the same workspace. For every other request, issue the usual resumable upload session and verify bytes and size server-side. |
| `POST /collections/{collection_id}/search` | Returns the top `top_k` passages (1 to 20) from ready documents. Runs vector and keyword search for 20 fused candidates, then reranks them with Jina against the query. Returns passages only, with no answer. Requires collection access. |
| `POST /collections/{collection_id}/documents/ingest` | Starts first-time indexing for one or more finalized upload IDs. Accepts an idempotency key and returns HTTP 202 with the per-document job IDs. |
| `POST /collections/{collection_id}/documents/{document_id}/retry` | Queues a failed document, or a ready one with no searchable chunks, for indexing again. Returns HTTP 202 with the new job ID. Returns 409 if the document has chunks, is already queued or running, or the same bytes are already indexed in the collection. Requires a write role. |
| `POST /collections/{collection_id}/documents/{document_id}/reingest` | Accepts an idempotency key and optional approved extraction, chunking, or enrichment settings compatible with the active collection embedding profile. Reads the recorded raw object generation and returns HTTP 202 with a job ID. Direct model changes to collection settings. A repeat can complete as a no-op. |
| Collection settings update | An authorized change to the target embedding profile starts a collection-wide migration and returns its job ID. The settings view shows progress, failure, or activation using the job status API. |
| `GET /collections/{collection_id}/jobs/{job_id}` | Returns authorized job status, stage, and safe failure information. |
| `POST /collections/{collection_id}/chat/stream` | Creates a conversation on the first turn and returns its ID. Follow-ups provide that conversation ID. Streams server-sent events: `conversation` (ID), `delta` (answer text), then `done` (message ID, final answer, validated citations with passage text) or `error` (safe message). A document turn is saved only when its citations are valid; a routed turn (`sql`, `summary`, `multistep`) is sent as one delta and saved without passage citations. Optional structured results and chart data come later. |
| `POST /collections/{collection_id}/ask` | Routes the question and returns one answer (not streamed) with `route` (`hybrid`, `sql`, `summary`, or `multistep`, the route that produced the answer), validated citations for document answers, and passages when `include_contexts` is set. Optional `history` (earlier messages) or `conversation_id` makes it a follow-up; `standalone_question` then holds the rewritten question when it changed. Requires collection access. |
| `GET /collections/{collection_id}/conversations`, `.../conversations/{conversation_id}` | Lists saved conversations with messages, in order, including citations. |
| `GET /collections/{collection_id}/documents/{document_id}/original` | Returns the stored original for the source viewer. PDFs open inline at the cited page (`#page=N`); other types download as attachments. |

Keep raw uploads durable before queuing work. A document points to an immutable bucket object generation and records its original UTC upload time. Recheck source read and destination write permissions when linking a reused upload. A hash match against an inaccessible source follows the same client-visible flow as a new upload. After independently verifying the uploaded bytes, storage may deduplicate internally. Shared objects keep separate document permissions. Maintain a reference count or derive references transactionally before cleaning up objects. Check authorization again when a source is opened. Use provisional quotas of 500 MB per collection and 10 URLs when URL ingestion launches. Reserve upload capacity transactionally and expire unused reservations.

## Ingestion and reuse

1. Validate content type and resource limits in a worker. Extract text and layout from supported files. Preserve page regions, or sheet and row coordinates for structured data.
2. Use Docling with RapidOCR and table structure enabled for PDF parsing and printed scans. Prefer embedded text where usable. Retry full-page OCR for pages with missing or broken text layers. Route user-marked handwriting pages to Document AI and normalize the result to the same page format. Record uncertain spans and support reviewed transcript corrections.
3. Create deterministic LlamaIndex nodes. Store `SOURCE`, `PREVIOUS`, and `NEXT` links and verify cross-page links. Add `PARENT` and `CHILD` links when evaluation shows a recurring need for larger context. Store authoritative title, headings, source location, upload time, extraction method, and access scope. Keep operational IDs and upload time out of model and embedding text.
4. Start with title, heading, and source text. Trial one generated enrichment at a time, beginning with one or two questions each chunk can answer. Use those questions as retrieval input and cite the original passage. CSV, XLSX (one dataset per sheet), and JSON arrays are also stored as typed dataset tables in PostgreSQL; nested dict cells are flattened into dotted columns.
5. Stage the OpenSearch index under a versioned name. Verify that all bulk writes succeeded and are searchable before publishing the active index pointer in PostgreSQL. Keep the previous serving index available throughout the build.

| Identity | Reuse rule |
|---|---|
| Raw blob | Workspace plus verified file hash. Bucket object generation identifies the exact bytes. |
| Parsed artifact | Workspace, file hash, and extraction profile, including parser and OCR versions, language, settings, and any transcript revision. For page artifacts also include page identity. |
| Chunk ID | Document ID, canonical source locator, and hash of normalized source text. Repeated text at different locations has distinct IDs. |
| Enrichment | Workspace and hash of the exact enrichment input, prompt, and model profile. |
| Embedding | Workspace, hash of the exact embedding input, and embedding profile including model version, dimensions, and document embedding settings. |
| Index membership | An indexing run records active chunk versions, relationships, citation metadata, and keyword search data. It can reference existing vectors. |

Selecting the same authorized file again in the browser can transfer zero file bytes. Reingesting a document by ID reads its stored source. With the same profile and complete cached artifacts, reingestion makes zero new OCR, enrichment, or embedding calls. A chunking change can reuse parsed pages. A generation model, answer prompt, or reranker change applies at query time.

Before calling an OCR, enrichment, or embedding provider, atomically claim the artifact key in PostgreSQL using a renewable lease. Return a completed artifact immediately. If another worker holds a valid lease, wait or reschedule and read its result. Only the current lease holder can publish the result. After expiry, a new holder can retry. Send the same provider idempotency key on retries where supported. If a worker dies after the provider charges but before it persists the result, recovery can incur another charge.

When the target embedding profile changes in collection settings, stage vectors in an index sized for that profile. Continue serving the active index while the migration incorporates documents added, reingested, or deleted during the build. Check the collection revision at activation and catch up if it has advanced. Switch the active OpenSearch index name and query embedding profile together in one PostgreSQL transaction. A failed migration leaves the existing pair active. Pin each chat request to its starting index and profile. Preserve prior published citation coordinates while the associated sources remain authorized.

Write the job and an outbox entry in one database transaction. The publisher may deliver a job more than once. Enforce uniqueness on artifact keys and index membership, and use bounded attempts, job leases, and a reconciler for expired work. Fence index activation so a stale run cannot overwrite a newer run or revive a deleted document. Document deletion revokes retrieval and source access immediately, then schedules cleanup. Check candidate document access and deletion state against PostgreSQL before using OpenSearch hits as evidence.

## Conversation memory

Authorize the conversation, caller, workspace, and collection before reading any turns. PostgreSQL stores the ordered transcript. After a turn commits, cache recent turns in Redis under the workspace, collection, and conversation IDs with a configurable expiry. Check the cached transcript revision against the latest committed turn. On expiry, eviction, stale data, or Redis failure, load the same recent turns from PostgreSQL. Recheck access to prior source evidence before using it in a follow-up.

Summary memory: LlamaIndex `ChatSummaryMemoryBuffer` keeps each conversation's working copy in `conversation_memory`, through a `PostgresChatStore` (`rag/memory/memory.py`). The buffer's token budget (`CHAT_MEMORY_TOKEN_LIMIT`, default 1500) decides what stays verbatim. Older turns are summarized into a leading SYSTEM message. The transcript stays in `messages`, which holds citations and sequence numbers, and the buffer never writes to it. After a turn is saved, the working copy gets the question and answer and is compacted, which costs one model call only when something overflows. Reads take the summary and recent turns from the working copy and pass them to the prompt as JSON data. A missing working copy is reseeded from the transcript. If a memory update fails, the working copy is deleted so the next read reseeds it. The memory update runs in the request after the save. Move it to a Celery task once latency matters. Summaries use the small `GEMINI_SUMMARY_MODEL` (default `gemini-3.5-flash-lite`), not the answer model. Token counts use the buffer's tiktoken tokenizer, which only approximates Gemini's count.

## Retrieval, vision, and citations

### Query flow and routes

FastAPI authenticates the caller and checks the conversation's workspace and collection. Query preparation loads recent turns and rewrites a follow-up into a question that stands on its own (`rag/routing/rewriter.py`, one call to the small `REWRITE_MODEL`, default `GEMINI_SUMMARY_MODEL`). A turn with no earlier messages makes no call. The model is told to leave a question unchanged when it already stands alone, is about the chat itself, or has an unclear referent, and any failure or unusable reply keeps the question as it is. The rewritten question drives routing, document search, table SQL, and the planner. Chat saves the user's own words, and document chat shows the model both forms. `/ask` takes earlier messages as `history` or a saved chat's `conversation_id` (read only, never written; 404 if it is not the caller's in this collection; not both) and reports the rewrite in `standalone_question`. The router (`rag/routing/classifier.py`, one small structured Gemini call) then picks exactly one route. `/ask` and chat use the same routing, and `/ask` returns the route that produced the answer in `route`.

| Route | When the router picks it | What runs |
|---|---|---|
| `hybrid` | One question answered from document text (PDF, DOCX, slides): facts, definitions, examples, dates | Document search with cited answers. Also the fallback for every other route. |
| `sql` | One question answered from the rows of one table: look up, filter, list, count, calculate | DuckDB SQL over that one table; one model call |
| `summary` | Summarize or give an overview of one whole document | Map step plus `tree_summarize` over that document's chunks |
| `multistep` | Several parts, or one part needs another's answer, from tables, documents, or both | Plan-and-execute |

Routing rules:

- The same router call answers `whole_document` (does the user want a whole document summarized?). Below 0.5, or when missing, `summary` becomes `hybrid` and `router_summary_downgraded` is logged, so a fact question about a named document is searched rather than summarized.
- `sql` must name a known table by number. An unknown route, table, or invalid output falls back to `hybrid` with a logged reason (`router_route_unknown`, `router_table_unknown`, `router_output_invalid`).
- A failed table or summary answer is answered by document search, and `/ask` then reports `hybrid`.
- Collections with documents but no tables are routed too, so the router call runs once per question everywhere.
- There is no graph route. Graph retrieval is not part of this architecture (deferred by the owner, 2026-12-04).

Chat streams the final model call of `summary` and `multistep` answers: everything before it (plan, steps, map step, lower tree levels, all database reads) runs first, then the final call streams, so the first token arrives when that call starts. A `sql` answer is sent as one delta (it has no second call). Routed answers are saved without passage citations, because multistep sub-answers number their passages separately. A plan or summary that fails before streaming leaves the turn to document chat. Document chat streams token by token.

### Table route (`sql`)

The table's rows are read from PostgreSQL through `rag_readonly` (`rag/structured/query.py`) and copied into a fresh, locked, in-memory DuckDB (`rag/structured/duck_tables.py`). Dict cells become columns; list cells become child tables joined on `source_row`. The model sees the exact column names and DuckDB types, the distinct values of text columns that have at most 12 (so it filters on `= 'Store Manager'` instead of a pattern that also matches "Assistant Manager"), 3 sample rows, and the names of any step variables, and writes one SELECT (`rag/structured/sql_query.py`, `PLAN_THINKING_LEVEL`). Values from earlier steps are bound `$name` parameters, never text in the SQL. The SQL runs with external access off, locked settings, and a time limit (`TABLE_SQL_TIMEOUT_MS`); it cannot read files, the network, other tables, or PostgreSQL. A failed query goes back to the model with DuckDB's error up to `TABLE_QUERY_RETRIES` (default 2) more times, and each failure is logged as `structured_query_failed` (question, SQL, error, attempt, variable names but not values). A missing column or record returns `NOT_FOUND`. The answer is the computed value under the line "Computed from the table:"; no second model call writes a sentence. The `sql` route reads one table. A plan step can join several (see Multistep route): each dataset is then copied under its own name (the file name, plus the sheet for multi-sheet files), and its child tables are named `<dataset>_<column>`.

The SQL is model-written. This is a temporary exception (see CLAUDE.md): replace it with a structured query spec and backend-generated, parameterized, read-only SQL before production (see Structured calculations).

### Multistep route (plan-and-execute)

The planner (`rag/routing/planner.py`, one structured Gemini call) splits the question into at most `PLAN_MAX_STEPS` sub-questions. Each names its source (a numbered table or the documents), the earlier steps it depends on, and the values it takes from them as `{name}` placeholders. A table step can list `join_tables` when one table does not hold every needed column (orders hold SKUs; the category is in inventory); all of them are copied into the same DuckDB. The planner sees each table's columns, and list or dict columns show the fields inside them (`items (list of records with fields sku, qty, unit_price)`), read from the first rows through `rag_readonly`. Each step asks for one value, in the form a later table step can match (an ID, SKU, or code rather than a name). The plan is checked in code (dependencies only on earlier steps, placeholders match inputs, known tables); an invalid plan or a failed call falls back to documents.

The executor (`rag/routing/executor.py`) runs steps in waves: steps whose dependencies are done run at the same time. Each step gets a status: `ok`, `not_found` (no cited passages, `NOT_FOUND` from the table, or no value), `failed` (error), or `blocked` (a dependency was not `ok`; the step never runs). Failures are never passed along as answers. A table step does not fall back to documents. A document step that feeds a later step has its answer cut down to the short value by one extra model call. A record value passed to a document step is written as `field: value` pairs. One final call writes the answer only from `ok` steps and says which parts could not be found. If no step is `ok`, the answer is the no-evidence text; a one-step plan returns that step's answer with no final call.

The plan, value-extraction, and final calls use `PLAN_MODEL` (empty means `GEMINI_MODEL`) with a lower Gemini thinking level (`PLAN_THINKING_LEVEL`, default `low`; `PLAN_SYNTHESIS_THINKING_LEVEL`, default `minimal`). Each step is logged as `plan_step` (source, dependencies, status, duration). Bridge entities (names, IDs) are not stored as chunk metadata, so a document second hop depends on search finding the value.

Every other model call also sets a thinking level (2026-12-04): the `/ask` and chat answer (`ANSWER_THINKING_LEVEL`, default `minimal`), the SQL-writing call in `sql` routes and table steps (`TABLE_SQL_THINKING_LEVEL`, default `low`), the summary map and tree calls (`SUMMARY_THINKING_LEVEL`, default `minimal`), and the follow-up rewrite (`REWRITE_THINKING_LEVEL`, default `minimal`). The chat first-token metric `rag_chat_first_token` is labeled by `route` and timed from the arrival of the chat request, so it includes the rewrite, the router, and any failed route before the fallback.

### Summary route

`summary` summarizes one document, named by number from the ready documents sorted by filename. The pipeline (`rag/routing/summary.py`) loads that document's chunk text in document order (page, then chunk position; at most `SUMMARY_MAX_CHUNKS`). If the document has more than `SUMMARY_MAP_BATCH` chunks (default 10), a map step first asks the model for each batch's named items, figures, and counts, with up to `SUMMARY_MAP_WORKERS` calls at once. The notes keep their order and go to a LlamaIndex `SummaryIndex` in `tree_summarize` mode with `use_async`, using `SUMMARY_INSTRUCTIONS`. When the document also has typed tables, exact table facts (row counts, value counts for columns with at most 12 values, number ranges, list item totals) are computed in code through `rag_readonly` (`rag/structured/profile.py`) and added to the question, so counts come from the table, not the text; a profile failure is logged (`summary_profile_failed`) and the summary runs without it.

The answer starts with the document name as a heading and says how many chunks were used when the document is over the cap. If no document is named, the answer lists the documents and asks the user to choose one. Nothing is stored, so each summary question repeats its model calls. Chunks indexed before `chunk_index` existed sort by page only; re-upload them for full order.

### Document search (`hybrid`)

The `hybrid` route, and document steps inside plan-and-execute, run the same pipeline with the same access filters: filtered exact k-NN search over OpenSearch `knn_vector` fields and BM25 keyword search, run at the same time on two threads (the request context is copied to each, so spans and log fields stay attached). Each branch retrieves 20 candidates. The branch scores are rescaled to 0..1 and merged with weights (`RETRIEVAL_VECTOR_WEIGHT`, `RETRIEVAL_KEYWORD_WEIGHT`), deduplicated, and reranked with Jina's reranker against the question, so the reranker decides which evidence matters. Candidate IDs are logged before and after reranking. Chunks are selected within a token budget (roughly 5–8 passages), with authorized neighbors added where useful. Tune these numbers against evaluated corpus sizes.

If no relevant evidence remains, the answer says it was not found. Otherwise prompt assembly keeps evidence separate from instructions (extracted content is untrusted), the LLM call is guarded by cost limits and prompt-injection checks, and citations are validated. The model writes `[n]` markers internally. The server checks them against the supplied passages, then removes them from the answer text, streamed or saved. The response shows the cited passages as a Sources list and includes a `trace_id`. Only `ready` documents are searched.

### Citations and vision

Validate citation IDs against the supplied evidence and authorize the source when opening it. For chart, diagram, or ambiguous handwriting questions, a bounded vision step can view selected page images or crops. If a critical value remains unclear, surface the uncertainty. Evaluate ColPali as a page-image retrieval branch if visual pages regularly miss the candidate set. Benchmark page recall, latency, and index cost before adopting it.

## Structured calculations

Today the `sql` route and table steps run model-written SQL on a DuckDB copy (see Table route). That is the temporary exception; this section is the production target that replaces it. Dataset versioning, units, currency, and dataset descriptions are not built yet.

Normalize CSV and XLSX sheets into typed, versioned datasets. Store column types, units, currency, source rows, and import warnings. Index a short dataset description in LlamaIndex for discovery. Admit PDF or handwritten tables to calculation only after validating the relevant rows and columns.

A validated analysis request pins an authorized dataset version and specifies the operation, measure, group-by columns, typed filters, and optional time comparison. Use a bounded set of operations and backend-generated, parameterized read-only SQL. Validate identifiers against that version's schema and apply execution time and result limits. Compute over all matching rows using decimal arithmetic for monetary values.

Import blank numeric cells as null and preserve explicit zeroes. For sums and averages, report missing-value counts and return an unavailable result when all matching values are null. Preserve duplicate rows unless the request specifies a deduplication rule. Ask for the intended unit, currency, or period when aggregation is ambiguous. If a required formula value is missing or known to be stale, explain which cells need a recalculated value and withhold the affected calculation. When no eligible dataset exists, ask for the structured source needed to answer.

Combined questions (tables and documents) go through the `multistep` route: the planner orders the steps, so a computed result can feed a document search and the reverse. Return structured results, applied filters, units, and dataset version. Render charts from those values and cite the same dataset version with sheet and row provenance. Cite document pages for narrative evidence.

## Observability and evaluation

Rollout is staged. Each stage builds on the previous one.

1. **Logging (now):** structlog writes JSON logs to container stdout from FastAPI and Celery. Each line carries `request_id`, plus `job_id` or `conversation_id` where relevant. Never log raw document text, private chats, or credentials.
2. **Celery monitoring (now):** Flower runs privately in Compose and shows workers, queues, tasks, and retries. Enable worker events.
3. **Metrics (built):** OpenTelemetry instruments (`observability/metrics.py`) export to Prometheus when `APP_MODE=local` and to Cloud Monitoring otherwise. Prometheus scrapes the API on port 9464 and each worker child on 9464 plus its pool index. Grafana shows request rate, 5xx ratio, latency by route and stage, first-token time, provider errors, retries and rate limits, query routes, ingestion throughput and queue depth, documents by status, index freshness, and token use and cost per question. Labels are route templates, stages, and outcomes only, never document, user, or conversation IDs. Prices come from `GEMINI_INPUT_PRICE_PER_MTOK` and `GEMINI_OUTPUT_PRICE_PER_MTOK`, and cost stays unpriced at 0.
4. **Tracing and cloud (later):** OpenTelemetry spans across FastAPI and Celery, with trace IDs attached to logs. For GKE, `APP_MODE=cloud` exports to Cloud Monitoring, Cloud Logging, and Cloud Trace.
5. **LLM inspection (later):** LangSmith or Langfuse for model and retrieval traces. Default to redacted inputs and outputs. Keep raw document text, private chats, and credentials out of traces.

Evaluation: `ops/rag_eval.py score` sends each sample to `/ask`. A labeled dataset (every sample has `kind`, `expected_route`, and `expected_values`, such as `evals/v2/questions.json`) gets deterministic checks on every answer (`utils/eval_checks.py`): route accuracy, expected values (numbers within 0.01 or 0.1%, text ignoring case and hyphens), and not-found answers for questions the data cannot answer. Ragas (Faithfulness, AnswerRelevancy, ContextRecall, ContextPrecision, FactualCorrectness in recall mode) scores document, summary, multistep, follow-up, and vague answers. A follow-up sample (`evals/v2/followups.json`) lists `earlier_turns`, which are sent to `/ask` first; the last question is sent with their answers as `history`, and Ragas judges it against `intended_question`, because the judge does not see the earlier turns; a metric is skipped when its inputs are empty, because routed answers have no passages. The judge model is `GEMINI_JUDGE_MODEL`. Record retrieved IDs and passages, reference answers, and actual output per sample, and report results per kind. Track handwriting transcription accuracy, visual page recall, and cache reuse separately.

## References

- [OpenSearch exact k-NN search](https://docs.opensearch.org/latest/vector-search/vector-search-techniques/knn-score-script/)
- [OpenSearch BM25 similarity](https://docs.opensearch.org/latest/mappings/mapping-parameters/similarity/)
- [Docling OCR configuration](https://github.com/docling-project/docling/blob/main/docling/datamodel/pipeline_options.py)
- [Google Document AI Enterprise OCR](https://docs.cloud.google.com/document-ai/docs/enterprise-document-ocr)
- [ColPali paper](https://arxiv.org/html/2407.01449v4)
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
- [LangSmith trace privacy controls](https://docs.langchain.com/langsmith/mask-inputs-outputs)
