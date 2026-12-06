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
| Neo4j | Knowledge graph only (entities, relations, chunk links, community summaries); chunks and vectors stay in OpenSearch (2026-12-06) |
| Redis | Recent conversation turns with a TTL, other short-lived caches, and rate limits, with a separate Celery broker in production |
| Cloud Storage | Private, durable raw files and versioned extraction artifacts |
| Vertex AI | Initial generation and embedding provider behind separate application interfaces |
| OpenRouter | Non-Gemini models per stage (`TABLE_SQL_MODEL`, `PLANNER_MODEL`, `PLAN_SYNTHESIS_MODEL` set to `openrouter/<model>`, such as Qwen3-Next-80B Instruct), only on hosts that honour the JSON schema and keep no data. Gemini runs on Vertex AI with `GEMINI_VERTEX=true` |
| Google Document AI | Handwriting OCR and an approved fallback for difficult printed scans |
| GKE | Runs versioned Docker images for the application, workers, and operational services |
| sqlglot | Parses and checks model-written table SQL (the guard) before it runs on PostgreSQL |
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
| `api/question_router.py`, `rag/routing/` | The question rewriter (`rewriter.py`), the router (`classifier.py`), the summary route (`summary.py`), and plan-and-execute (`planner.py`, `executor.py`) |
| `rag/structured/` | Table parsing at ingest (`parse.py`, `ingest.py`), child tables for nested cells (`flatten.py`, `load.py`), per-collection access (`access.py`), table lookup and prompt description (`table_schema.py`), the SQL guard (`sql_guard.py`), table SQL (`sql_query.py`, `query.py`), and table facts for summaries (`profile.py`) |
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
| `POST /collections/{collection_id}/search` | Returns the top `top_k` passages (1 to 20) from ready documents. Runs vector and keyword search for `RERANK_CANDIDATES` (40) fused candidates, then reranks them with Jina against the query. Answers (`/ask`, chat) keep up to `ANSWER_TOP_K` (20) reranked passages, at most `ANSWER_CONTEXT_MAX_CHARS` of text, and none below `RERANK_MIN_SCORE`. Returns passages only, with no answer. Requires collection access. |
| `POST /collections/{collection_id}/documents/ingest` | Starts first-time indexing for one or more finalized upload IDs. Accepts an idempotency key and returns HTTP 202 with the per-document job IDs. |
| `POST /collections/{collection_id}/documents/{document_id}/retry` | Queues a failed document, or a ready one with no searchable chunks, for indexing again. Returns HTTP 202 with the new job ID. Returns 409 if the document has chunks, is already queued or running, or the same bytes are already indexed in the collection. Requires a write role. |
| `POST /collections/{collection_id}/documents/{document_id}/reingest` | Accepts an idempotency key and optional approved extraction, chunking, or enrichment settings compatible with the active collection embedding profile. Reads the recorded raw object generation and returns HTTP 202 with a job ID. Direct model changes to collection settings. A repeat can complete as a no-op. |
| Collection settings update | An authorized change to the target embedding profile starts a collection-wide migration and returns its job ID. The settings view shows progress, failure, or activation using the job status API. |
| `GET /collections/{collection_id}/jobs/{job_id}` | Returns authorized job status, stage, and safe failure information. |
| `POST /collections/{collection_id}/chat/stream` | Creates a conversation on the first turn and returns its ID. Follow-ups provide that conversation ID. Streams server-sent events: `conversation` (ID), `status` (multistep only, before the answer: a progress note such as "Planning the steps", "Step 2 of 3 done", "Writing the answer"; not answer text and not saved), `delta` (answer text), then `done` (message ID, final answer, validated citations with passage text) or `error` (safe message). A document turn is saved only when its citations are valid; a routed turn (`sql`, `summary`, `multistep`) is sent as one delta and saved without passage citations. Optional structured results and chart data come later. |
| `GET /collections/{collection_id}/documents` | Lists the collection's documents with `status` (`queued`, `processing`, `ready`, `failed`), `error_message`, and `updated_at`, newest change first. Read access. The chat page's Documents panel uses it. |
| `POST /collections/{collection_id}/documents/{document_id}/reingest` | Queues a ready or failed document again from its stored original (202, new `job_id`). Index time clears the document's old chunks first, then rewrites chunks, scan flags, dataset tables, and (by identity) the summary tree. 409 when the document is queued or running. Write access. |
| `POST /collections/{collection_id}/ask` | Routes the question and returns one answer (not streamed) with `route` (`hybrid`, `sql`, `summary`, or `multistep`, the route that produced the answer), validated citations for document answers, passages when `include_contexts` is set, and the table queries that ran with their rows (`executed_sql`: the SQL as the model wrote it, with short table names) when `include_sql` is set (evals). Optional `history` (earlier messages) or `conversation_id` makes it a follow-up; `standalone_question` then holds the rewritten question when it changed. Requires collection access. |
| `GET /collections/{collection_id}/conversations`, `.../conversations/{conversation_id}` | Lists saved conversations with messages, in order, including citations. |
| `GET /collections/{collection_id}/documents/{document_id}/original` | Returns the stored original for the source viewer. PDFs open inline at the cited page (`#page=N`); other types download as attachments. |

Keep raw uploads durable before queuing work. A document points to an immutable bucket object generation and records its original UTC upload time. Recheck source read and destination write permissions when linking a reused upload. A hash match against an inaccessible source follows the same client-visible flow as a new upload. After independently verifying the uploaded bytes, storage may deduplicate internally. Shared objects keep separate document permissions. Maintain a reference count or derive references transactionally before cleaning up objects. Check authorization again when a source is opened. Use provisional quotas of 500 MB per collection and 10 URLs when URL ingestion launches. Reserve upload capacity transactionally and expire unused reservations.

## Ingestion and reuse

1. Validate content type and resource limits in a worker. Extract text and layout from supported files. Preserve page regions, or sheet and row coordinates for structured data.
2. Use Docling with RapidOCR and table structure enabled for PDF parsing and printed scans. Prefer embedded text where usable. Retry full-page OCR for pages with missing or broken text layers. Route user-marked handwriting pages to Document AI and normalize the result to the same page format. Record uncertain spans and support reviewed transcript corrections.
3. Create deterministic LlamaIndex nodes. Store `SOURCE`, `PREVIOUS`, and `NEXT` links and verify cross-page links. Add `PARENT` and `CHILD` links when evaluation shows a recurring need for larger context. Store authoritative title, headings, source location, upload time, extraction method, and access scope. Keep operational IDs and upload time out of model and embedding text.
4. Start with title, heading, and source text. Trial one generated enrichment at a time, beginning with one or two questions each chunk can answer. Use those questions as retrieval input and cite the original passage. CSV, XLSX (one dataset per sheet), and JSON arrays are also stored as typed dataset tables in PostgreSQL; nested dict cells are flattened into dotted columns. A spreadsheet with more than `TABLE_TEXT_MAX_ROWS` rows (default 1000) skips Docling text chunking, which took over 45 minutes and nearly 3 GB for a 5,575-row CSV; it is indexed as one short overview per sheet (row and column counts, columns with types and listed values, the first 20 rows), and its questions are answered by SQL. The typed table is written as before. After a document indexes, the worker builds its summary tree in the background (see Summary route).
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

FastAPI authenticates the caller and checks the conversation's workspace and collection. Query preparation loads recent turns and rewrites every question (2026-12-05: first questions too, not only follow-ups) into one that stands on its own and is specific (`rag/routing/rewriter.py`, one call to the small `REWRITE_MODEL`, default `GEMINI_SUMMARY_MODEL`). The call also gets the collection's catalog: each table's file, sheet, and columns (cut to 300 characters) and each document's file name, with no table names or IDs. A follow-up gets its referents from the earlier turns; a vague question about table data is rewritten into one specific question with a measure and grouping from the listed columns ("Which region is best?" becomes "Which region has the highest total revenue?"), so the router and the SQL model see a concrete question and the answer reports the interpretation in `standalone_question`. A collection with no tables or documents and no earlier turns makes no call. The model is told to leave a question unchanged when it is already specific, is about the chat itself, or has an unclear referent, and any failure or unusable reply keeps the question as it is. The rewritten question drives routing, document search, table SQL, and the planner. Chat saves the user's own words, and document chat shows the model both forms. `/ask` takes earlier messages as `history` or a saved chat's `conversation_id` (read only, never written; 404 if it is not the caller's in this collection; not both) and reports the rewrite in `standalone_question`. The router (`rag/routing/classifier.py`, one TypeSafe decision call) then picks exactly one route. Its `sql` and `multistep` criteria list the collection's tables by file and columns, because the route question is answered separately from the table question and otherwise cannot tell a column question from a document question. `/ask` and chat use the same routing, and `/ask` returns the route that produced the answer in `route`.

| Route | When the router picks it | What runs |
|---|---|---|
| `hybrid` | One question answered from document text (PDF, DOCX, slides): facts, definitions, examples, dates | Document search with cited answers. Also the fallback for every other route. |
| `sql` | One question answered from the rows of one table: look up, filter, list, count, calculate | Guarded PostgreSQL SQL over that one table and its child tables; one model call |
| `summary` | Summarize or give an overview of one whole document, including its overall story or ending | GraphRAG global search over the document's community summaries when `GRAPH_GLOBAL_SEARCH` is on and the document has them; otherwise one call over its stored summary tree (or its chunks when it is short); "still being prepared" until a long document's tree is ready |
| `multistep` | Several parts, or one part needs another's answer, from tables, documents, or both | Plan-and-execute |

Routing rules:

- The same router call answers `whole_document` (does the user want a whole document summarized?). Below 0.5, or when missing, `summary` becomes `hybrid` and `router_summary_downgraded` is logged, so a fact question about a named document is searched rather than summarized.
- `sql` must name a known table by number. An unknown route, table, or invalid output falls back to `hybrid` with a logged reason (`router_route_unknown`, `router_table_unknown`, `router_output_invalid`).
- A failed table or summary answer is answered by document search, and `/ask` then reports `hybrid`.
- Collections with documents but no tables are routed too, so the router call runs once per question everywhere.
- There is no graph route (2026-12-06). The graph is a third retrieval branch inside `hybrid` and the source of global search for `summary`; see Knowledge graph below. The router's `multihop` flag (a document question that needs facts from two places) raises the graph weight and candidate count for that question only; document-only multihop stays on `hybrid`, and `multistep` is for table or dependent-value questions.

Chat streams the final model call of `summary` and `multistep` answers. For `summary`, everything before it (database reads) runs first. For `multistep` (2026-12-05), the response starts right after routing: the plan and its steps run inside the stream on the stream's own database connection, sending a `status` event when planning starts, after each step finishes (`iter_plan` yields results as they complete), and before the final call; the first answer token arrives when that call starts. A plan that fails answers from document search inside the same stream, without passage citations. A `sql` answer is sent as one delta (it has no second call). Routed answers are saved without passage citations, because multistep sub-answers number their passages separately. A summary that fails before streaming leaves the turn to document chat. Document chat streams token by token.

### Table route (`sql`)

Ingest stores each sheet as a typed table `ds.d_<uuid>` (`source_row` plus NUMERIC, DATE, or TEXT columns) and, for each column whose cells are lists or records, a child table joined on `source_row` (`rag/structured/flatten.py`, `load.py`, metadata in `dataset_child_tables`): a list of records gives one child row per record, a list of values one row per value in `value`, a record one row. Text columns with at most 12 distinct values store them in the column metadata. Every table is granted only to its collection's role `rag_c_<collection hex>`. Deleting a collection row drops its `ds` tables (main and child) and then its role, in the same transaction (migration 0009, a `BEFORE DELETE` trigger on `collections`).

At question time the tables are looked up in `dataset_tables` for this collection only (`table_schema.py`). The model sees short table names (`t`, or the dataset name when a step joins several; child tables are named after their column, `<dataset>_<column>` when joined), the column names and types, the stored short value lists (so it filters on `= 'Store Manager'` instead of a pattern that also matches "Assistant Manager"), 3 sample rows with cells cut to 40 characters inside a block marked as untrusted data, and the names of any step variables. It writes one PostgreSQL SELECT (`rag/structured/sql_query.py`, `TABLE_SQL_THINKING_LEVEL`). The guard (`sql_guard.py`, sqlglot) accepts one SELECT or UNION/INTERSECT/EXCEPT of SELECTs with no writes, `INTO`, row locks, or settings; only the listed short names and its own CTE names, unqualified; only allowlisted functions (so no `query_to_xml`, `set_config`, `pg_sleep`, `pg_read_file`, `dblink`); and only known `$name` parameters. It rewrites short names to the `ds` tables and `$name` to bound psycopg parameters; a record value is offered as one parameter per field (`$top_patient_id`), several records as one list per field. The SQL runs through `rag_readonly` inside `collection_session` (`access.py`): a read-only transaction that does `SET LOCAL ROLE rag_c_<collection hex>`, `statement_timeout` (`TABLE_SQL_TIMEOUT_MS`), and `work_mem` (64MB), in a savepoint per attempt, reading at most `MAX_RESULT_ROWS + 1` rows. `rag_readonly` has no SELECT on `ds` itself (migration 0008); it is a member of each collection role WITH INHERIT FALSE, SET TRUE, so another collection's table is refused by PostgreSQL even if the guard missed it. A guard refusal or database error goes back to the model with its message up to `TABLE_QUERY_RETRIES` (default 2) more times, each logged as `structured_query_failed` (question, SQL, error, attempt, variable names but not values). A missing column or record returns `NOT_FOUND`. The answer is the computed value under the line "Computed from the table:"; no second model call writes a sentence.

The SQL is model-written by design (owner's decision, 2026-12-05). Its safety comes from the guard, the per-collection role, and the read-only, time-limited session above. Tables ingested before migration 0008 have no child tables; re-upload them so list and record cells can be queried. Collection roles are not dropped when a collection is deleted (open item).

### Multistep route (plan-and-execute)

The planner (`rag/routing/planner.py`, one structured Gemini call) splits the question into at most `PLAN_MAX_STEPS` sub-questions. Each names its source (a numbered table or the documents), the earlier steps it depends on, and the values it takes from them as `{name}` placeholders. A table step can list `join_tables` when one table does not hold every needed column (orders hold SKUs; the category is in inventory); all of them, with their child tables, are listed in the same SQL prompt. The planner sees each table's columns, and list or dict columns show the fields inside them (`items (list of records with fields sku, qty, unit_price)`), read from the child-table metadata (`dataset_child_tables`). Each step asks for one value, in the form a later table step can match (an ID, SKU, or code rather than a name). The plan is checked in code (dependencies only on earlier steps, placeholders match inputs, known tables); an invalid plan or a failed call falls back to documents.

The executor (`rag/routing/executor.py`) runs steps in waves: steps whose dependencies are done run at the same time. Each step gets a status: `ok`, `not_found` (no cited passages, `NOT_FOUND` from the table, or no value), `failed` (error), or `blocked` (a dependency was not `ok`; the step never runs). Failures are never passed along as answers. A table step does not fall back to documents. A document step that feeds a later step has its answer cut down to the short value by one extra model call. A record value passed to a document step is written as `field: value` pairs. One final call writes the answer only from `ok` steps and says which parts could not be found. If no step is `ok`, the answer is the no-evidence text; a one-step plan returns that step's answer with no final call.

The plan, value-extraction, and final calls use `PLAN_MODEL` (empty means `GEMINI_MODEL`) with a lower Gemini thinking level (`PLAN_THINKING_LEVEL`, default `low`; `PLAN_SYNTHESIS_THINKING_LEVEL`, default `low`). Each step is logged as `plan_step` (source, dependencies, status, duration). Bridge entities (names, IDs) are not stored as chunk metadata, so a document second hop depends on search finding the value.

Every other model call also sets a thinking level (2026-12-04): the `/ask` and chat answer (`ANSWER_THINKING_LEVEL`, default `low`), the SQL-writing call in `sql` routes and table steps (`TABLE_SQL_THINKING_LEVEL`, default `low`), the summary tree and answer calls (`SUMMARY_THINKING_LEVEL`, default `low`), and the question rewrite (`REWRITE_THINKING_LEVEL`, default `low`). The chat first-token metric `rag_chat_first_token` is labeled by `route` and timed from the arrival of the chat request, so it includes the rewrite, the router, and any failed route before the fallback.

### Summary route

Since 2026-12-06 a document with community summaries is answered by global search (see Knowledge graph); the tree below answers every other document. Summary answers have their own timeout, `SUMMARY_ANSWER_TIMEOUT_MS` (120 s); at the 30 s default a long summary timed out, retried, and fell back to hybrid.

`summary` summarizes one document, named by number from the ready documents sorted by filename.

**Summary tree (2026-12-05, owner's decision; built once per document).**
- **When it is built:** after a document indexes, the worker queues `ingestion.build_summary_tree`
  (`workers/tasks.py`, `rag/summary_tree/`).
- **What it reads:** every chunk, in document order (page, then chunk position, then chunk ID),
  with no cap (`load_all_chunks` pages through OpenSearch).
- **How it is built:**
  - LlamaIndex's `TreeIndex` builds it: each run of `SUMMARY_TREE_FANOUT` (10) consecutive
    chunks gets a summary (level 1), then each run of 10 summaries gets one (level 2), until at
    most 10 nodes are left. The index graph is read back into levels with each node's chunk
    range. A document of 10 chunks or fewer has no nodes; the answer reads its chunks directly.
  - Calls within a level run at the same time, with `SUMMARY_TREE_MODEL` (empty means
    `GEMINI_MODEL`) at `SUMMARY_THINKING_LEVEL`, logged under the `summary_tree` stage.
  - Each call has its own timeout, `SUMMARY_TREE_TIMEOUT_MS` (180 s); the Gemini client retries
    429s and 5xx errors itself. A failed build is marked `failed`; the document's summary questions say it is still being prepared until a rebuild succeeds.
- **Storage:** `summary_trees` holds status and identity; `summary_tree_nodes` holds level,
  position, chunk range and text (migration 0010). Both cascade on document deletion.
- **Cache identity:** a hash of the ordered chunk IDs and texts, the model, and `PROMPT_VERSION`.
  A build whose identity matches a ready tree makes no model calls. Re-indexing with changed
  chunks, a new model or a new prompt rebuilds the tree.
- **Backfill:** `make summary-trees COLLECTION_ID=…` queues builds for documents indexed earlier.
  A queue failure after indexing is logged (`summary_tree_queue_failed`) and does not fail the
  document.

**Answering.**
- **With a ready tree:**
  - The route reads the most detailed level that has at most `SUMMARY_CONTEXT_NODES` (60) nodes.
  - It answers in one call over those parts, in order, plus the exact table facts below.
  - Chat streams that call. The whole document is covered, so the answer has no cap note.
- **With no tree:**
  - A short document (at most `SUMMARY_CONTEXT_NODES` chunks, so no tree is built) is answered
    in the same one call over its chunks.
  - A long document whose tree is still building or failed gets a "summary is still being
    prepared" reply. There is no per-question fallback, so no partial summary is passed off as
    whole.
- `SUMMARY_INSTRUCTIONS` tell the model to say when the context does not cover part of the
  document and never to guess it. Before this change, the eval caught a capped summary inventing
  a novel's ending.

**Table facts.** When the document also has typed tables, exact table facts are computed in code
through `rag_readonly` (`rag/structured/profile.py`) and added to the question. They are row
counts, value counts for columns with at most 12 values, number ranges, and list item totals, so
counts come from the table, not the text. A profile failure is logged (`summary_profile_failed`)
and the summary runs without it.

**Other behavior.**
- The answer starts with the document name as a heading.
- If no document is named, the answer lists the documents and asks the user to choose one.
- Docling chunks carry their position in the document (fixed 2026-12-05; before that, every
  Docling chunk had position 0, so order within a page was arbitrary). Re-upload older Docling
  documents for exact order.

### Knowledge graph (2026-12-06, owner's decision; pilot on the v4 novel)

Neo4j (compose service, bolt on 127.0.0.1) stores the graph only. Chunks, vectors, BM25 and tables stay in OpenSearch and PostgreSQL; chunk IDs are shared, so graph hits load their text from OpenSearch and nothing is chunked or embedded twice.

- **Build** (`rag/graph/build.py`, Celery task `ingestion.build_graph`, queued after indexing when `GRAPH_ENABLED`; `make graph COLLECTION_ID=… DOCUMENT_IDS=…` for earlier documents): LlamaIndex `PropertyGraphIndex` with `SimpleLLMPathExtractor` on the small model (`GRAPH_EXTRACT_MODEL`, empty = `GEMINI_SUMMARY_MODEL`), entity names normalized, a MENTIONS link from every chunk to each entity it names, and only the entity names embedded. Chunk nodes carry `collection_id` and `source_document_id`; every search filters on them. The identity is a hash of the chunks, model and `GRAPH_VERSION`; an unchanged document makes no extraction calls. Deleting a document deletes its chunk nodes, communities and unreferenced entities.
- **Retrieval branch** (`rag/graph/search.py`, `fused_search`): the question's entities are found by embedding (no model call), their chunks are loaded from OpenSearch, and `weighted_fusion` merges them with vector and keyword results. `RETRIEVAL_GRAPH_WEIGHT` 0 skips the branch. A multihop question uses `RETRIEVAL_GRAPH_MULTIHOP_WEIGHT`, `GRAPH_MULTIHOP_TOP_K` and a second hop. A graph error is logged (`graph_branch_failed`) and the other two branches answer. Stage `graph_search` is a Langfuse span.
- **Communities** (`rag/graph/communities.py`, built after the graph; `GRAPH_COMMUNITY_MIN_SIZE`, `GRAPH_COMMUNITY_MAX`): networkx Louvain (seeded) groups the document's entities; the small model writes one report per community from its relations and the OpenSearch chunks that name its members (`graph_community` usage). `:Community` nodes carry `document_id`, `collection_id`, size, document position (0 to 1) and a version.
- **Global search** (`rag/graph/global_search.py`, used by the `summary` route when `GRAPH_GLOBAL_SEARCH` is true): a map call per community report, in parallel (`GRAPH_GLOBAL_WORKERS`), keeps the facts that help (NONE is dropped); one merge call (the answer model at `SUMMARY_THINKING_LEVEL`, `SUMMARY_ANSWER_TIMEOUT_MS`) writes the answer with the exact table facts, reports in document order. Stages `graph_global_map` and `graph_global_reduce` are spans and `llm_usage` stages. `/ask` and chat share this path; chat streams the merge call. A document with no communities, or a Neo4j error (`graph_communities_failed`), uses the summary tree.
- **Measured (2026-12-06):** novel_multihop 20/28 (was 10/28), novel_hard 9/10; summaries 3/7 (tree 3/7, claim coverage 0.62 vs 0.78). Known gaps: a "how does it end" question lost coverage, documents without a graph (IRS PDF, CSV, scans) get no communities, and the parallel map calls met Vertex 504s. The summary tree stays until global search wins.
- **Output rail:** the model output rail (`self_check_output`) is skipped for `summary` answers, which read as file dumps to it; the leak check still runs on them.

### Document search (`hybrid`)

The `hybrid` route, and document steps inside plan-and-execute, run the same pipeline with the same access filters: filtered exact k-NN search over OpenSearch `knn_vector` fields and BM25 keyword search, run at the same time on two threads (the request context is copied to each, so spans and log fields stay attached). Each branch retrieves 20 candidates. The branch scores are rescaled to 0..1 and merged with weights (`RETRIEVAL_VECTOR_WEIGHT`, `RETRIEVAL_KEYWORD_WEIGHT`), deduplicated, and reranked with Jina's reranker against the question, so the reranker decides which evidence matters. Candidate IDs are logged before and after reranking. Chunks are selected within a token budget (roughly 5–8 passages), with authorized neighbors added where useful. Tune these numbers against evaluated corpus sizes.

If no relevant evidence remains, the answer says it was not found. Otherwise prompt assembly keeps evidence separate from instructions (extracted content is untrusted), flagged chunks are marked untrusted (see Prompt-injection guard rails), and citations are validated. The model writes `[n]` markers internally. The server checks them against the supplied passages, then removes them from the answer text, streamed or saved. The response shows the cited passages as a Sources list and includes a `trace_id`. Only `ready` documents are searched.

### Prompt-injection guard rails (2026-12-06, owner's decision: NeMo Guardrails)

`app/guardrails/`. NeMo Guardrails 0.25.0 runs its `self check` rails on our own Gemini model (`provider.py` registers it with NeMo; calls are logged as `llm_usage` stages `guard_input`, `guard_output`, `guard_document`). The model is `GUARDRAILS_MODEL` (empty means `GEMINI_SUMMARY_MODEL`). `GUARDRAILS_ENABLED=false` turns everything off.

- **Question rail:** `/ask` and chat check the user's own words before the rewrite. A blocked question gets a fixed refusal and no further model calls. The verdict is cached by question text.
- **Answer rail:** `/ask` answers pass the output rail (internal names, prompt or config disclosure, raw dumps, a bare fixed token). A deterministic leak check (`leaks.py`: `ds.*` tables, `rag_c_*` roles, connection strings, keys) also runs on the final text of every chat turn. Streamed text already sent cannot be recalled, so chat has the deterministic check on the saved and `done` text, not the model rail.
- **Document rail at ingest:** after chunking and before embedding, `InjectionScanner` (a LlamaIndex `TransformComponent`) matches each chunk against instruction-like patterns (`patterns.py`). A matching chunk, or every chunk with `GUARDRAILS_DOC_SCAN=all`, goes to the NeMo document rail, whose policy allows story text such as "ignore him". A blocked chunk is kept and gets metadata `injection_risk` and `injection_reason` (dropping it could lose evidence). At question time `GUARDRAILS_DOC_ACTION=wrap` sends it to the answer model with an untrusted-passage note, and `exclude` drops it from answers. `ops/backfill_injection_scan.py` scans chunks already indexed.
- **Prompt hardening:** the question goes into the summary, planner, synthesis, SQL and value-extract prompts inside `<question>` tags with a rule that it is data, and a typed closing tag is neutralized (`untrusted.py`).
- **Failure behavior:** a rail that cannot run never fails a request. Questions and answers pass; a chunk that matched a pattern stays flagged. The failure is logged as `guardrail_failed`.
- **Install:** NeMo is installed with `--no-deps` (`requirements-guardrails.txt`) because its `fastembed` dependency pins `huggingface-hub<2`, which conflicts with `transformers` 5.26 (Docling). `fastembed` only serves embedding-based dialog matching, which these rails do not use. Pin `LLMRails` to 0.25.0: it is deprecated, removal no earlier than 0.27; the newer `Guardrails` class only supports OpenAI-compatible URLs.

### Citations and vision

Validate citation IDs against the supplied evidence and authorize the source when opening it. For chart, diagram, or ambiguous handwriting questions, a bounded vision step can view selected page images or crops. If a critical value remains unclear, surface the uncertainty. Evaluate ColPali as a page-image retrieval branch if visual pages regularly miss the candidate set. Benchmark page recall, latency, and index cost before adopting it.

## Structured calculations

The `sql` route and table steps run guarded, model-written SQL on PostgreSQL (see Table route). This section lists what is still to build around it: dataset versioning, units, currency, and dataset descriptions.

Normalize CSV and XLSX sheets into typed, versioned datasets. Store column types, units, currency, source rows, and import warnings. Index a short dataset description in LlamaIndex for discovery. Admit PDF or handwritten tables to calculation only after validating the relevant rows and columns.

A validated analysis request pins an authorized dataset version and specifies the operation, measure, group-by columns, typed filters, and optional time comparison. The model writes the SELECT against that version's tables; the guard and the collection role limit it to those tables, and execution time and result limits apply. Compute over all matching rows using decimal arithmetic for monetary values.

Import blank numeric cells as null and preserve explicit zeroes. For sums and averages, report missing-value counts and return an unavailable result when all matching values are null. Preserve duplicate rows unless the request specifies a deduplication rule. Ask for the intended unit, currency, or period when aggregation is ambiguous. If a required formula value is missing or known to be stale, explain which cells need a recalculated value and withhold the affected calculation. When no eligible dataset exists, ask for the structured source needed to answer.

Combined questions (tables and documents) go through the `multistep` route: the planner orders the steps, so a computed result can feed a document search and the reverse. Return structured results, applied filters, units, and dataset version. Render charts from those values and cite the same dataset version with sheet and row provenance. Cite document pages for narrative evidence.

## Observability and evaluation

Rollout is staged. Each stage builds on the previous one.

1. **Logging (now):** structlog writes JSON logs to container stdout from FastAPI and Celery. Each line carries `request_id`, plus `job_id` or `conversation_id` where relevant. Never log raw document text, private chats, or credentials.
2. **Celery monitoring (now):** Flower runs privately in Compose and shows workers, queues, tasks, and retries. Enable worker events.
3. **Metrics (built):** OpenTelemetry instruments (`observability/metrics.py`) export to Prometheus when `APP_MODE=local` and to Cloud Monitoring otherwise. Prometheus scrapes the API on port 9464 and each worker child on 9464 plus its pool index. Grafana shows request rate, 5xx ratio, latency by route and stage, first-token time, provider errors, retries and rate limits, query routes, ingestion throughput and queue depth, documents by status, index freshness, and token use and cost per question. Labels are route templates, stages, and outcomes only, never document, user, or conversation IDs. Every model call is logged once as `llm_usage` (stage, model, input and output tokens with thinking counted as output, cost in USD, duration) and counted in `rag_llm_tokens` and `rag_llm_cost` by model and stage (`observability/llm_usage.py`). Gemini calls are caught by one LlamaIndex instrumentation handler on the root dispatcher, which pairs each chat or completion start and end event by span; call sites name their stage with `llm_stage` (`rewrite`, `answer`, `chat`, `planner`, `table_sql`, `value_extract`, `plan_synthesis`, `summary`; otherwise `other`). The planner uses `chat` with a JSON schema instead of `structured_predict`, because LlamaIndex's Gemini `structured_predict` calls Gemini directly and emits no event. The TypeSafe router logs its reported usage under `route`. Prices are per model in `LLM_PRICES_PER_MTOK` (JSON `{"model": [input, output]}`); `GEMINI_MODEL` falls back to `GEMINI_INPUT_PRICE_PER_MTOK` and `GEMINI_OUTPUT_PRICE_PER_MTOK`, and an unpriced model costs 0.
4. **Tracing and cloud (later):** OpenTelemetry spans across FastAPI and Celery, with trace IDs attached to logs. For GKE, `APP_MODE=cloud` exports to Cloud Monitoring, Cloud Logging, and Cloud Trace.
5. **LLM inspection (built, opt-in):** Langfuse traces from the API and the worker (`observability/langfuse_tracing.py`), off unless `LANGFUSE_TRACING_ENABLED=true` and the `LANGFUSE_*` keys are set; `LANGFUSE_TRACING_ENVIRONMENT` (default `development`) keeps local traces apart. One trace per `/ask` (`answer-question`), `/search` (`search-passages`), and chat turn (`chat-turn`): a root `chain` observation with the user's own words as input and the answer as output, the user ID, the conversation as session, and the collection ID, route, and rewritten question as metadata. `timed_stage` stages are child observations (search stages `retriever`, `table_sql_run` `tool` with the SQL and rows, `plan_step` with its sub-question and result, `rerank` with the passages). LlamaIndex model, embedding, and rerank calls come from the OpenInference instrumentor (`openinference-instrumentation-llama-index` 4.3.10, the newest that supports `llama-index-core` 0.14.6) as generations with model and tokens, named after their `llm_stage`; the TypeSafe router is a manual `route-question` generation. Langfuse adds its processor to the app's tracer provider, its default filter drops the HTTP span, and the chat root stays open across the streamed response. Credentials never enter traces. **Raw text (owner's decision, 2026-12-05):** when on, traces carry raw question text, retrieved passages, table rows, and answers to Langfuse, so each query can be debugged end to end; this replaces the earlier plan of redacted traces. Credentials and embeddings stay out. If a deployment must not send document text to Langfuse Cloud, the options are masking (`mask_otel_spans`) or a self-hosted Langfuse. The worker is traced as one `index-document` trace per indexing job (filename in, chunk count out, document and job IDs as metadata) with `parse_document`, `ocr_document`, `embed_chunks`, and `index_tables` stages. Embedding vectors and embedded chunk text are hidden (`TraceConfig`). Gemini thinking tokens are added to each generation's output tokens before export, so Langfuse cost matches `llm_usage`.

Evaluation: `ops/rag_eval.py score` sends each sample to `/ask`. A labeled dataset (every sample has `kind`, `expected_route`, and `expected_values`, such as `evals/v2/questions.json`) gets deterministic checks on every answer (`utils/eval_checks.py`): route accuracy, expected values (numbers within 0.01 or 0.1%, text ignoring case and hyphens), and not-found answers for questions the data cannot answer. Ragas (Faithfulness, AnswerRelevancy, ContextRecall, ContextPrecision, FactualCorrectness in recall mode) scores document, summary, multistep, follow-up, and vague answers. A follow-up sample (`evals/v2/followups.json`) lists `earlier_turns`, which are sent to `/ask` first; the last question is sent with their answers as `history`, and Ragas judges it against `intended_question`, because the judge does not see the earlier turns; a metric is skipped when its inputs are empty, because routed answers have no passages. The judge model is `GEMINI_JUDGE_MODEL`. Record retrieved IDs and passages, reference answers, and actual output per sample, and report results per kind. Track handwriting transcription accuracy, visual page recall, and cache reuse separately.

Golden-SQL eval (`make eval-sql`, `ops/sql_eval.py`, logic in `utils/sql_gold_eval.py` and `utils/sql_result_match.py`): each item of `evals/v3/sql_gold.json` has a question and a golden SQL query over `t`. The golden query runs through the same guard and read-only collection session as model SQL, and must contain the item's expected values, or the eval stops. The question goes through the whole workflow (`/ask?include_sql=true`), and the result of the last query that ran is compared with the golden result, not the query text: cells normalized (numbers to 2 places, text case-folded, a first-of-month date equals its month), rows as a multiset, column names and order ignored. Scores per item: `execution_accuracy` (same rows; extra columns allowed), `exact_result` (no extra columns), and `route_is_sql`. With `LANGFUSE_*` keys the items are upserted into the Langfuse dataset `retail-sql-gold` (input: question; expected output: golden SQL and rows) and each run is a Langfuse experiment with these scores; a local report is always written. Multistep questions keep the value checks, because they run several queries.

## References

- [OpenSearch exact k-NN search](https://docs.opensearch.org/latest/vector-search/vector-search-techniques/knn-score-script/)
- [OpenSearch BM25 similarity](https://docs.opensearch.org/latest/mappings/mapping-parameters/similarity/)
- [Docling OCR configuration](https://github.com/docling-project/docling/blob/main/docling/datamodel/pipeline_options.py)
- [Google Document AI Enterprise OCR](https://docs.cloud.google.com/document-ai/docs/enterprise-document-ocr)
- [ColPali paper](https://arxiv.org/html/2407.01449v4)
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
- [LangSmith trace privacy controls](https://docs.langchain.com/langsmith/mask-inputs-outputs)


## Answer context, neighbors, and prompt caching (2026-12-06)

- **Context size.** `/ask`, chat, and multistep document steps retrieve `RERANK_CANDIDATES` (40), rerank, and keep up to `ANSWER_TOP_K` (20) passages above `RERANK_MIN_SCORE`, at most `ANSWER_CONTEXT_MAX_CHARS` (24,000) of text. The best passage is always kept.
- **Neighbors.** `NeighborPostprocessor` (`rag/retrieval/neighbors.py`, a LlamaIndex node postprocessor) adds the `NEIGHBOR_CHUNKS` (1) chunks before and after each of the `NEIGHBOR_TOP_N` (5) best passages, by `chunk_index` in the same document, while the text cap allows. Neighbors are real chunks with their own citation IDs. Chunks indexed before `chunk_index` existed have none and get no neighbors. `NEIGHBOR_CHUNKS=0` turns it off.
- **Prompt caching.** Gemini caches a repeated prompt prefix by itself. Prompts now put what repeats first (instructions, summary parts, passages, history) and the question last. `llm_usage` logs `cached_input_tokens` and prices them at `GEMINI_CACHED_INPUT_PRICE_FACTOR` (0.1). Explicit context caching comes with the planned small-collection full-text mode. A semantic (answer) cache is planned later.
- **Langfuse.** New stages: `guard_question`, `guard_answer` (guardrail observations with the verdict), `neighbors` (retriever, with how many chunks were added), `clear_old_chunks` (reingest). The request trace metadata carries `guardrails`, `answer_top_k`, and for chat `blocked`.
