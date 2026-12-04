# Archive

Older session history. Claude reads this file only when a task needs earlier context. It is not loaded at session start. Current decisions and open items are in [CHANGELOG.md](CHANGELOG.md).

## 2026-12-04 full CHANGELOG detail (moved when the CHANGELOG was cut to one line per decision)

### 2026-12-04

- Latency (user goal: first token within 3 s on every route). Stage medians before: summary final call 5.5 s, answer 2.9 s, SQL writing 1.9 s, plan 1.7 s, rewrite 1.1 s, rerank 0.7 s, search 0.6 s, router 0.5 s. The slow calls used Gemini's default thinking; flash with `minimal` thinking cut one answer prompt from 1.85 s to 0.76 s, so a self-hosted 4B/8B model was not pursued. New settings `ANSWER_THINKING_LEVEL`, `SUMMARY_THINKING_LEVEL`, `REWRITE_THINKING_LEVEL` (default `minimal`) and `TABLE_SQL_THINKING_LEVEL` (default `low`, as before).
- Chat first token after the change (same 8 questions): hybrid 3.5 / 5.9 s (was 7.2 / 8.7), sql 3.1 / 2.9 s (was 2.7 / 4.0), summary heading 1.2 / 1.0 s and total 6.2 / 5.1 s (was 15–22 s total), multistep 7.1 / 10.3 s (was 9.1 / 14.4). Still open: "NPS in Q3 2026" is routed to `sql` in chat (0.53), fails, and falls back (+2.3 s); SQL writing (1.8–3 s) and the plan call (1.6–1.8 s) dominate sql and multistep.
- Quality check after the change (user decision: 10 questions, not 57; `evals/v2/quick10.json`, report `report-quick10-2026-12-04.json`): 10/10 pass, routes 10/10, document faithfulness 1.0. Summary S01 took 4.8 s (was 19.4 s).
- Follow-up rewriter and `/ask` `history` / `conversation_id`: `evals/v2/followups.json` (10 follow-ups, 10 vague): 20/20 value checks, all 10 follow-ups rewritten correctly. Table answers in `/ask` are a bare value, so Ragas answer relevancy and factual correctness score them low. `rag_eval.py` now writes the report before Ragas and records a failed judge call as None.
- Eval v2 (new synthetic data, fictional retailer): `evals/v2/build_data.py` (seeded; run in a throwaway container with `fpdf2==2.9.0`, which is not in any image) writes `evals/v2/data/` (orders.json with nested customer, item list and tags; inventory.csv; staff.xlsx with staff and stores sheets; 2 PDFs, 1 DOCX, 1 PPTX) and `evals/v2/questions.json`: 57 questions (15 table, 20 document, 4 summary, 12 multistep, 6 not in the data), each with `expected_route` and `expected_values`. Table references are computed with pandas. Document text is in `evals/v2/documents.py`. M06 needs orders joined to inventory (two tables), which one table SQL cannot do.
- Eval v2 rerun after the multistep and executor fixes (`evals/v2/report-2026-12-04b.json`, collection `72446e12-…`): 55 of 57 value checks, route accuracy 0.94. T03 and T07 answers are right; their expected values include numbers the questions do not ask for (fix needs the user's go-ahead). Ragas documents: faithfulness 1.0, answer relevancy 0.93, context recall 0.95, context precision 0.97. Current routes, summary guard, `/ask` `route`, and DuckDB table SQL are described in CLAUDE.md and docs/architecture.md.
- Eval scoring: `rag_eval.py score` detects a labeled dataset (every sample has `kind`) and runs deterministic checks (`app/utils/eval_checks.py`: route, expected values as numbers or text, not-found phrases) on every question, plus Ragas on document, summary, and multistep answers. Added Ragas `FactualCorrectness` (recall mode, against the reference). Metrics whose inputs are empty (routed answers have no passages) are skipped. Eval collection: `72446e12-72c4-44ae-99cf-f0b8cf81ed3b` (reuse it; ingest took 31 s).
- Not covered yet: dict keys that differ only by case or punctuation map to the same column name, and the last one wins. The tests use small synthetic frames, not the demo files.
- Extra model calls per multi-hop question: 1 plan, plus 1 extraction per document step that feeds a later step, plus 1 synthesis, plus up to 2 retries per failing table step. These are not in the cost metrics.
- Deferred (user decision): storing bridge entities (names, IDs) as chunk metadata at ingest.
- Summary detail: chunks load in document order (`metadata.page`, then `metadata.chunk_index`). Documents indexed before `chunk_index` existed sort by page only; re-upload them.
- Summary map step: documents over `SUMMARY_MAP_BATCH` (10) chunks get one extraction call per batch (`SUMMARY_MAP_WORKERS`, default 4, in parallel). The final `tree_summarize` uses `SUMMARY_INSTRUCTIONS` and writes from the notes. Extra LLM calls: about chunks/10 per summary; not in cost metrics or behind leases.
- Summary answers checked by hand against `docs/demo-docs/`. Medical JSON: all figures and ICD codes correct, but it does not flag the duplicate names (Kavya Pillai, Imran Rao). Transactions: totals correct, but the region breakdown is completed-only and the answer does not say so; pending (43 rows, $630,362.25) is not mentioned. Taxonomy: omits Address Data, Phone Number Data, and EHIC Data, and the "be vigilant with partial data" rule.
- `RAG_READONLY_PASSWORD` must not contain URL-special characters such as `@`: compose puts it into `READONLY_DATABASE_URL` without encoding, and psycopg then misreads the host. Details in ARCHIVE.

### 2026-12-03

- Eval dataset flow: `make eval-dataset` runs `rag_eval.py generate` over `/inputs` (Docling or page extraction, then Document AI OCR for PDFs with no text layer). LlamaIndex writes about `EVAL_QUESTIONS_PER_PAGE` (default 2) questions per chunk with reference answers, using `GEMINI_JUDGE_MODEL`. Output is `evals/$EVAL_DATASET`, to be reviewed by hand before scoring.
- Judge stays on Gemini (`GEMINI_JUDGE_MODEL=gemini-4-hydrogen`, not yet verified as a real model ID). OpenAI as a second provider is an open decision.
- Removed `evals/milestone1/` (frozen cases, baseline script, and results). Baseline history is in git. `docs/plan.md` still describes that set as done; not changed.
- `evals/demo-questions.md` is a manual UI checklist. It is not used by the Ragas harness.
- Chat now applies all four routes, like `/ask` (`routed_chat_answer`, `routed_chat_events`). The parts are answered first, then the synthesis streams. Composed chat answers have no citations. The UI tests had only run document search, which is why multistep looked broken. Not yet re-run against the live UI.

### 2026-12-02

- Data trap: "Kavya Pillai" and "Imran Rao" each appear twice in `synthetic_medical_records_list.json`, under different patient IDs.
- Metrics: OpenTelemetry instruments in `observability/metrics.py`. `APP_MODE=local` exports to Prometheus (API on 9464; each worker child on 9464 plus its pool index). Any other mode exports to Cloud Monitoring. The GCP exporter is alpha `1.9.0a0`, the only build that matches SDK 1.29.
- Compose: Prometheus at 127.0.0.1:9090, Grafana at 127.0.0.1:3001 (3000 is the web app). `GRAFANA_ADMIN_PASSWORD` is now required in `.env`. Grafana reads it only when its volume is first created, so a later change needs a volume reset or a password reset in Grafana.
- Cost: answer-model tokens are counted from Gemini `usage_metadata`. Prices come from `GEMINI_INPUT_PRICE_PER_MTOK` and `GEMINI_OUTPUT_PRICE_PER_MTOK` and default to 0, so cost stays unrecorded until they are set. The router, summary, and composed-answer calls are not counted yet. Cost is not persisted in PostgreSQL.
- Not built: embedding cache hit rate, embedding drift, and feedback metrics. The Cloud Monitoring path has not run against GCP. Counters appear in Prometheus only after their first event.
- Dependency: `onnxruntime==1.20.1` is pinned in `src/requirements.txt`. Scanned PDFs need it for RapidOCR. Without it, indexing failed with "onnxruntime is not installed".
- Ops: a Docker Desktop bind-mount problem can leave `data/storage` unwritable for API or worker. Recreate those containers with `--force-recreate` after recreating the folder.
- Document AI (`rag/providers/document_ai.py`): a PDF that Docling reads no text from goes to Document OCR when `DOCUMENT_AI_PROCESSOR_ID` is set. Empty means off. Needs `GOOGLE_CLOUD_PROJECT`, `DOCUMENT_AI_LOCATION`, and `DOCUMENT_AI_CREDENTIALS_FILE` (mounted read-only at `/secrets/gcp-credentials.json`). Billed per page. Not yet run against the live service.
- `GET /workspaces/{id}/collections` lists a workspace's collections for any member. The web home page does not show the list yet.
- `question_routed` and `structured_query` logs include the question text. Treat API logs as sensitive.
- Manual step: `rag_readonly` needs `LOGIN` and a password (`ALTER ROLE`). Migration 0007 does not set it. Its password must match `RAG_READONLY_PASSWORD`.
- Open: CSV indexing is slow (518 chunks took 698 s), and the Jina rate-limit cause is unconfirmed. The medical JSON must be a top-level array. CSV re-uploads wait until the worker is started again.

## 2026-12-04 second move (from CHANGELOG): resolved, superseded, or now recorded in CLAUDE.md and docs/architecture.md

### 2026-12-04

- `rag_chat_first_token` fixed: it was recorded only for document chat and started after the rewrite and router. It now starts when the chat request arrives, is recorded on every route, and carries a `route` label; `chat_timing` logs the route.
- Routing (user decision): removed the `graph` route (graph retrieval deferred; plan item marked deferred, not deleted), and replaced `mixed` plus the `decompose` flag with one route, `multistep`. Routes are now `hybrid`, `sql`, `summary`, `multistep`. Reason: in the last run, 8 of 11 multi-part questions reached plan-and-execute only through `decompose`. A `graph` or `mixed` choice from the model now falls back to hybrid (`router_route_unknown`).
- Summary guard: the same router call asks `whole_document` (does the user want a whole document summarized?). Below 0.5 or missing, `summary` becomes `hybrid` and `router_summary_downgraded` is logged. Route criteria were reworded (hybrid = facts from document text; sql = rows of one table, including one record's fields).
- `/ask` responses now carry `route` (`hybrid`, `sql`, `summary`, `multistep`); a failed table or summary answer reports `hybrid`.
- Router-only check on `a8840b09-…` (no re-ingest), run twice: 14 of 15 as expected. D2 now `hybrid` (0.97). All 9 PE multi-part questions get `multistep`. PE10 ("patient with blood group B-, list medications") gets `multistep`, expected `sql`: still answered from the table, with one extra plan call.
- Final architecture (user decision): the four routes, DuckDB table SQL, plan-and-execute, and weighted fusion are the target design. `docs/architecture.md` was rewritten to match (route table, per-route sections, `/ask` contract, no graph store; graph is not part of the architecture). `docs/plan.md` got status lines and a routing item. The Graph RAG plan item stays deferred for the owner to revisit. Superseded changelog lines were moved to ARCHIVE.md.
- Eval v2 baseline (`evals/v2/report-2026-12-04.json`, collection `72446e12-…`, TOP_K=5): 54 of 57 passed the value checks; route accuracy 47 of 51. Failures were all multistep. M06: a table step reads one table, but category is in inventory, not orders. M09: the planner asked for the product name, but orders only have SKUs. M07: SQL `role LIKE '%manager%'` picked the Assistant Manager, and the date was written "October 20, 2026", which the value check does not match against 2026-10-20. Route misses (answers still right): T11 and T12 went to multistep, T14 to hybrid, H17 to multistep. Ragas for document questions: faithfulness 1.0, answer relevancy 0.93, context recall 0.97, context precision 0.97. FactualCorrectness (recall) is 0.0 even on correct answers (H05), probably because the references are short fragments; don't trust it until the references are rewritten as full sentences. Median latency: hybrid 3.8 s, sql 3.4 s, multistep 8.1 s, summary 12.4 s. Routed chat answers are not streamed.
- `make check` passes (2026-12-04): ruff clean, 366 API tests passed, web checks passed. The import block in `src/app/rag/ingestion/indexing.py` (ruff I001) was reformatted; no code change.
- Table questions moved from generated pandas to DuckDB text-to-SQL (user decision): the table is read through `rag_readonly`, copied into a locked in-memory DuckDB (`structured/duck_tables.py`, nested cells flattened into child tables on `source_row`), and the model writes one SELECT (`structured/sql_query.py`) with `$name` parameters and a time limit (`TABLE_SQL_TIMEOUT_MS`). Removed `llama-index-experimental` and `polars`; added `duckdb==2.0.1`. Table SQL uses `PLAN_THINKING_LEVEL`. Rerun on `a8840b09-…` (reuse it; no re-ingest needed): 11 correct, 3 half (PE5 excluded the oldest patient by name and hit the duplicate "Imran Rao"; PE6 doc step not found; PE8 also named Metformin), 1 wrong (PE9 planner). Table SQL median 1.7 s, no failed SQL; T1 1.6 s (was 40 s).
- Latency: document search runs the vector and BM25 branches on two threads; summary `tree_summarize` uses `use_async`; table answers make one model call (the value under "Computed from the table:"). Baseline timings were measured, but the after-run is not done; the user asked to test with new questions instead. The baseline's last two summary requests returned 503, cause not investigated.

### 2026-12-03

- Open: `/ask` `include_contexts=true` response shape is not verified.

### 2026-12-02

- Not verified: web typecheck and build, and the chat UI after the latest rebuild.

## 2026-12-04 move (from CHANGELOG): superseded or resolved entries

### 2026-12-04

- Multi-hop: replaced the LlamaIndex `MultiStepQueryEngine` (removed `rag/routing/multistep.py`) with plan-and-execute. The planner (`rag/routing/planner.py`) makes one structured call; the plan is checked in code. The executor (`rag/routing/executor.py`) runs independent steps at the same time, blocks steps whose dependency was not `ok`, and logs `plan_step`. The final answer uses only `ok` steps. SubQuestionQueryEngine was not used: one pipeline covers both independent and bridge questions.
- Table code: the prompt has the exact schema (name, dtype, kind) and 3 sample rows. Earlier step values go in as variables (`ParamInstructionParser`). Failing code is retried with its error (`TABLE_QUERY_RETRIES`, default 2), and each failure is logged with its code. New settings: `TABLE_QUERY_RETRIES` and `PLAN_MAX_STEPS`.
- Plan-execute speed: the plan, value-extraction, and final calls now set a Gemini thinking level (`PLAN_THINKING_LEVEL=low`, `PLAN_SYNTHESIS_THINKING_LEVEL=minimal`), and can use their own model (`PLAN_MODEL`, empty means `GEMINI_MODEL`). Measured in the API container, 15 plans per level (PE1, PE4, PE7, PE8, PE9 × 3): plan median 4.6 s (default) / 3.6 s (medium) / 1.45 s (low) / 1.47 s (minimal), with identical plans at every level. Synthesis median 1.26 s (default) / 0.55 s (minimal). A one-step plan skips the final call. The PE9 planner sends "highest LDL" to documents at every level: a prompt or column-description problem, not thinking.
- New question set `evals/plan-execute-questions.md` (PE1–PE10), run live on a new collection (`aa3595a8-…`) with D1–D2, T1–T2, and S1. Results: every table call failed with `Name or service not known`. `RAG_READONLY_PASSWORD` in `.env` contains `@`, and compose puts it into `READONLY_DATABASE_URL` without URL-encoding, so psycopg reads the host as `…@postgres`. Fixed: the user changed the password, and `rag_readonly` was updated with `ALTER ROLE` to match.
- Rerun on new collection `59d6e459-…`: 9 of 15 correct, 3 half, 3 wrong (PE4, PE9, T1). Medians: plan 4.1 s to 1.8 s, plan_extract 1.6 s to 0.9 s; plan_synthesis unchanged at about 1.4 s. D1 now skips synthesis. Table code steps take 6.5–18 s per attempt and are now the slowest part.
- Superseded by the DuckDB change: open bug in `run_generated_code` (`structured/query.py`), reproduced in the container. (1) A last line ending in a quote (`avg if vals else "NOT_FOUND"`) is evaluated twice; the second eval gets the value, not code (`compile() arg 1 must be a string`), or a name such as `Imran Rao` (`invalid syntax`). This failed PE3, PE4, and T1, and T1 fell back to documents with a wrong average from 3 rows. (2) Step variables are passed as eval locals, so generator expressions cannot see them (`name 'blood_group' is not defined`). (3) The model still writes `isinstance(x, dict)`, which the sandbox rejects.
- The same run showed: the plan-execute statuses, blocking, and fallbacks worked. Document-only multi-hop answers (PE2, PE7) and the D1 and S1 answers are correct. The router sets `decompose=true` for single questions (D1, which adds a ~5 s plan call). D2 (a document question) was routed to `summary`; its map step hit a Gemini 504 after 90 s, then fell back to documents. The PE9 planner sent the LDL step to documents instead of the table.
- Found by checking answers against `docs/demo-docs/`: the earlier summaries dropped items (taxonomy: Address and Phone Number Data) and counts (transactions pending/refunded, medical patient and visit counts). Exact row counts for csv/xlsx/json are not in text chunks; they need the `sql` route or a profile (not built).
- Summary route: the router picks `summary` and names one document by number (`ready_documents`, sorted by filename). The pipeline loads that document's chunks (up to `SUMMARY_MAX_CHUNKS`, default 200) from OpenSearch and runs LlamaIndex `SummaryIndex` with `tree_summarize` (`rag/routing/summary.py`). Nothing is stored, so each summary question repeats its LLM calls.
- The answer is headed with the document name. If the document has more chunks than the cap, the answer says how many were used. Chunk order from OpenSearch is not document order. Summary LLM calls are not in the cost metrics or behind leases yet.
- A summary with no named document lists the documents and asks the user to pick one. A document with no chunks, or a failed summary, falls back to document search. Chat takes the same path.
- Collections with documents but no tables are now routed, so the decision model runs once per question there too. Those collections used to skip it.
- Not run against the live stack. The router's ability to pick `summary` is unverified.
- `TreeIndex` (stored, prebuilt) was not used: collections change often, so a stored tree would go stale and cost calls before anyone asks.

### 2026-12-03

- Routing: the router picks `hybrid`, `sql`, `graph`, or `mixed`, plus `decompose`. `sql` runs text-to-SQL on one table. `mixed` and `decompose` run the LlamaIndex `MultiStepQueryEngine` (`rag/routing/multistep.py`), and each sub-question is answered by SQL or document search.
- Removed the multiquery pipeline (`rag/routing/multiquery.py`, its tests). The old `parallel` route is gone. `/ask` and chat use the same routing.
- Routed chat answers (`sql`, `mixed`, `decompose`) stream as one delta and are saved without passage citations.
- Table data: list and dict text cells (such as `visits`) are parsed when the table loads, so the generated code reads them directly. The sandbox blocks `eval`, `ast`, `next()`, and names starting with `_`.
- Table answers: generated pandas code may not use imports, `dict`, or `eval` (the sandbox rejects them; the prompt lists the allowed built-ins). When the code fails to run, LlamaIndex returns error text instead of raising, and `structured_query_failed` now falls back to documents instead of showing that text as the answer.
- Scoring: `make eval-run` calls `/ask` for each sample, then scores Faithfulness, AnswerRelevancy, ContextRecall, and ContextPrecision. Not run yet.
- Retrieval design: a sufficiency check, then graph retrieval only on fallback. Still planned, not built. Multi-query was dropped from `docs/plan.md` and the code (see below). The `documents` route is hybrid search only; graph is the only retrieval step still to build.
- Correction: the router already exists (2026-11-30) and runs parallel and multistep. The architecture and plan edits above now describe it.
- Router fallbacks now log a warning with the reason (`router_output_invalid`, `router_table_unknown`, `router_no_usable_parts`).
- Changelog maintenance: moved superseded 2026-11-27 and 2026-11-30 sections to `ARCHIVE.md`.

### 2026-12-02

- Demo questions: `evals/demo-questions.md` has 33 hand-checked questions over the five collection files (document, table, mixed, vague, out-of-context). Table answers were computed from the JSON. Not yet run against the live API.
- Timing: chat logs `chat_timing` (retrieval and first token). Every `timed_stage` is logged and recorded as a histogram. `/ask` is not streamed, so its first token is not measured.
- Not started: the Ragas evaluation dataset and run. `ops/rag_eval.py` already has a Ragas harness that needs the dataset.
- Retry: `POST /collections/{id}/documents/{doc}/retry` re-queues a failed document, or a ready one with no chunks, so it goes through Document AI. Returns 409 when the document has chunks, is already in progress, or its bytes are already indexed.
- Chat (`/chat/stream`) tries the table route first, like `/ask`, then falls back to documents. The table turn opens its conversation before streaming, because the request connection closes after the route returns.
- Router prompt: several numbers from one table are one `table` question, not `parallel`.
- Table instruction: the model replies `NOT_FOUND` when a column or record is missing. That returns no table answer, so the document path answers.
- Temporary exception (CLAUDE.md): pandas code runs with no time limit off the main thread (`rag/structured/query.py`). Replace before production.

## 2026-12-02 details (moved from CHANGELOG)

- Verified: API tests 223 passed in the API image. `/ask` returned 12 for the Europe Pending question.
- `MultiStepQueryEngine` loop removed (`rag/routing/engine.py`); the router now supplies the decomposition.
- Two duplicate CSV uploads sit in other collections (`e24d5a98…`, `f04efa1d…`). The user chose to keep them.
- The original `synthetic_medical_records.json` is gone from `docs/demo-docs`. Only the `_list` copy remains.

## 2026-11-27 details (second move from CHANGELOG)

- Upload reading uses `SimpleDirectoryReader` through a temp file, deleted after each read. Its in-memory `fs` path failed in this version.
- Upload types: IPYNB is dropped (no `nbconvert`). DOCX needs `docx2txt`; EPUB needs `EbookLib` and `html2text`; all three are pinned in `requirements.txt`. Originals are stored with their extension.
- Docling is removed for now. Scans would need OCR in milestone 3.
- Duplicate guard detail: a unique partial index on `(collection_id, content_hash)` for unfailed documents (migration `0006`). A racing insert returns the winner as `duplicate`. The response names the existing file, not the new name.
- Chat memory budget `CHAT_MEMORY_TOKEN_LIMIT` (1500) and summary model `GEMINI_SUMMARY_MODEL` (`gemini-3.5-flash-lite`). Memory updates run in the request; move to Celery later.

## 2026-11-30 (moved from CHANGELOG)

- `make check`: ruff clean, 215 passed (Docker, 2026-11-30).

## 2026-11-27 (moved from CHANGELOG)

- Details dropped when the changelog was shortened: memory budget `CHAT_MEMORY_TOKEN_LIMIT` (1500) and summary model `GEMINI_SUMMARY_MODEL` (`gemini-3.5-flash-lite`); tiktoken counts only approximate Gemini's; memory updates run in the request (move to Celery later); milestone 1 accepted in `docs/plan.md`, baseline 4 of 5 hits, taxonomy miss is a milestone 3 fix; retrieval, indexing, and generation use LlamaIndex wrappers on native clients; `GOOGLE_OAUTH_CLIENT_ID` audience and `ALLOW_DEV_USER` dev mode; design decisions to measure stage timings and prompt caching before building the semantic cache; `/ask` and eval evidence files (`evals/milestone1/`, `evals/result.json`, `taxonomy*`).
- Next (duplicate of the open tuning item): BM25 keyword branch with reciprocal rank fusion and reranking, measured on the milestone 1 frozen cases.
- Settings: every config value is read in `src/app/config/settings.py` (grouped by section; `MAX_BATCH_FILES` added). Helpers take `settings` as an argument. Tests: 104 passed.
- Local stack checked end to end: two PDFs indexed (28 and 120 chunks), three chat queries answered with citations, and an off-topic question refused.

- Next (duplicate of the open tuning item): BM25 keyword branch with reciprocal rank fusion and reranking, measured on the milestone 1 frozen cases.
- Settings: every config value is read in `src/app/config/settings.py` (grouped by section; `MAX_BATCH_FILES` added). Helpers take `settings` as an argument. Tests: 104 passed.
- Local stack checked end to end: two PDFs indexed (28 and 120 chunks), three chat queries answered with citations, and an off-topic question refused.
- Docker: `make up` removes replaced images, stopped containers, and build cache older than 7 days (`prune-old`).

## 2026-11-26 (moved from CHANGELOG)

- Celery task definitions moved from `src/app/rag/tasks.py` to `src/app/workers/tasks.py`, next to the Celery app. Task names are unchanged, so queued jobs still run. Imports updated.
- `rag/providers/embedder.py` moved to `src/app/rag/embedder.py`; the `providers/` package is removed. Imports updated.
- Job and document status writes (`set_status`, `record_success`, `record_failure`) moved from `rag/indexing.py` to `src/app/db/jobs.py`. `indexing.py` imports them. `make check`: 84 passed.
- OpenSearch chunk index moved from `src/app/search/opensearch.py` to `src/app/rag/vectorstore.py`; the `search/` package is removed. Imports updated.
- Original-file storage moved from the `src/app/storage/` package to `src/app/rag/document_storage.py`, since it is only used by the RAG ingest and upload flow. Imports updated; `make check` run below.
- Domain exceptions (`StorageError`, `OriginalNotStoredError`, `EmbeddingError`, `RerankError`, `IndexingError`) now live in `src/app/exception_handling/exceptions.py`. `LocalStorage` shares one `_path` check for key validation. `make check`: 84 passed.
- PDF text extraction now uses LlamaIndex's `PDFReader` (`llama-index-readers-file==0.8.0`) instead of calling `pypdf` directly. Bytes go through an in-memory fsspec filesystem, so nothing touches disk. `pypdf` is bumped to 6.1.3, which the reader requires. `make check`: 84 passed.
- Route helpers moved out of `routes.py`: answer and chat steps to `src/app/api/answer_pipeline.py`, upload steps to `src/app/api/upload_pipeline.py`. Upload validation (`validate_upload`, `MAX_UPLOAD_BYTES`) moved to `src/app/storage/` (no `utils/` folder in the layout). `get_embedder` moved to `rag/providers/embedder.py`. Routes now only check requests and call pipelines. `make check`: 84 passed.
- Prompt text (`SYSTEM_INSTRUCTION`, `STREAM_INSTRUCTION`, `INSUFFICIENT_EVIDENCE`) and the style rules (`with_style`) moved to `src/app/rag/prompts.py`.
- Ingest queueing moved out of routes: `queue_document` in `workers/ingest.py` checks the stored original, records the job (`db/jobs.py`), and sends it to Celery. Routes only map a missing original to 409. Storage keys come from `original_key` in `storage/`.
- Collection queries (`insert_collection`, `collection_exists`, `collection_workspace`, `ready_document_ids`) moved to `src/app/db/collections.py`; `store_one` became `store_original` in `src/app/storage/`. Routes only wire them up.
- Dependencies moved to their owners: `get_db` to `src/app/db/connection.py`, `get_storage` to `src/app/storage/`. Storage picks its adapter with `Settings.is_cloud` instead of comparing `app_mode` strings. `make check`: 84 passed.
- Production-code review fixes: split long functions (routes, indexing, retrieval, providers, conversations, tasks) into named helpers under 20 lines; retrieval moved to `rag/retrieval.py`; `IndexJob` bundles indexing arguments; request IDs must use letters, digits, `-`, `_`; middleware typed; eval scoring moved to `src/app/evals/scoring.py` with tests. Single-document cases now hit on any accepted page (previously accepted pages could not count alone). `make check` passes (83 API tests). Rebuilt API and worker: baseline unchanged (4 of 5), chat stream and ingest verified.
- Milestone 1 item 5 built: chat screen (`apps/web/app/chat/`) with conversation list, streamed answers, numbered citations, and a source panel that opens the cited page of the stored original.
- `POST /collections/{id}/chat/stream` streams server-sent events (`conversation`, `delta`, `done`, `error`) and saves a turn only if its citations are valid. Conversations and originals: `GET .../conversations`, `GET .../conversations/{id}`, `GET .../documents/{id}/original`.
- Upload page polls `GET /collections/{id}/jobs/{job_id}` and shows queued, processing, ready, or failed per file. Collection Instructions now go into the system prompt for `/ask` and chat, below the citation rules.
- Answer format and length are set per collection (upload form) and added to the system prompt for `/ask` and chat.
- Repo moved from `services/api/` to `src/` (uncommitted). Ingest, search, and ask routes exist with tests, but were not logged until now.
- Local stack: Postgres `rag` user password was out of sync with `.env` (old volume). Fixed with `ALTER USER`; `make up`, `make migrate`, and `make check` pass.
- Milestone 1 item 3 built: collection form and multi-file upload page (`apps/web/app/page.tsx`), then one ingest call per stored file with per-file status. Browser calls the API directly, so CORS is set by `WEB_ORIGINS` (default localhost:3000).
- Web unit tests (`npm test`, node:test + tsx, no network) now run in the web build stage. `make check`: 56 API tests and web tests pass. CORS preflight checked live.
- Browser check (Playwright): two-PDF batch gave 201 collection, 200 upload, two 202 ingests, and both documents `ready` (worker logged 28 chunks). Mixed batch with a fake PDF showed "failed: File content is not a PDF" beside a queued file. Storage failure checked with curl (same calls as the page): one file blocked at its storage path failed with its own error, the other was queued, and ingest of the blocked file returned 409 with no rows. `.playwright-mcp/` is git-ignored. Page now styled (`apps/web/app/globals.css`). Workspace ID is no longer typed: it comes from build arg `NEXT_PUBLIC_WORKSPACE_ID` (set in `.env`). Replace with login in milestone 2. Postgres (5432) and Redis (6379) are published on 127.0.0.1 for GUI tools; local dev only. Added pgAdmin (127.0.0.1:5050) and RedisInsight (127.0.0.1:5540) containers. Their login comes from `PGADMIN_DEFAULT_EMAIL` and `PGADMIN_DEFAULT_PASSWORD` in `.env`, which are required; `make up` fails until they are set. No job-status polling, so progress stops at "queued". Milestone 1 items stay unchecked until milestone acceptance passes.

## 2026-11-25

- Created the design docs. Nothing is built yet.
- Shortened CLAUDE.md to about 40 lines and moved the invariants to architecture.md.
- Added the secret-file guard and lint hooks. Removed the git and style hooks at your request.
- Added the Graph RAG and parallel search design, and updated the docs to match.
- Moved from the changelog because the plan covers them: dependencies, open choices, blocked deletion, and `make check`.

## 2026-11-25

- Started milestone 1 scaffold: FastAPI API, Celery worker, Flower, Next.js web, Compose stack, `make check`.
- Added structlog JSON logs with request and job IDs, plus `/health` and an `ingestion.heartbeat` task.
- Dependencies added: fastapi, uvicorn, structlog, celery, redis, pydantic-settings, flower, next, react; dev: pytest, httpx, ruff.
- Local storage is a folder (`data/`, mounted into API and worker), not MinIO. Redis client pinned to 6.1.0 (kombu requires it).
- Stack verified: API `/health`, web, Flower, and worker JSON logs with a heartbeat job ID.
- Open: OpenSearch needs `vm.max_map_count=262144` on the host.
- Added Postgres schema (migration 0001) and a dev seed (0002), applied with `python -m app.migrate`. Added psycopg.
- Added collection create and multi-file PDF upload endpoints. Originals go to local folder when APP_MODE=local, else the cloud adapter (not built yet).
- Open: OpenSearch mappings wait for milestone 1 item 4. Browser form and cloud adapter not built. Milestone 1 items 3 to 6 not complete.
- Eval: `GEMINI_JUDGE_MODEL` (default `gemini-2.5-pro`) grades evals, separate from the RAG `GEMINI_MODEL`. `score` calls `/collections/{id}/ask` for each question and fills `response` and `retrieved_contexts`, then runs metrics. `evaluate` is ours because Ragas 0.4.4's rejects the collections metrics. Not yet run against live Gemini or Jina.
- Eval run (20 questions, Transformer notes, judge gemini-4-hydrogen, RAG gemini-3.5-flash): faithfulness 0.95, answer relevancy 0.87, context recall 1.00, context precision 0.98. Saved to `evals/result.json`. Judge timeout raised to 180 s for dataset build (shared client default stays 30 s). Scores cover factual questions only, not summaries.
- Known drawback: `/ask` summaries use only `top_k` passages (max 5 answer sources), so whole-document summaries are partial. Rerank scores are low (often under 0.15), so ranking is weak. Needs summary retrieval (milestone 3 graph/summary work).
