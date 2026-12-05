# Changelog

Read at the start of every session. One line per major decision. Details are in [ARCHIVE.md](ARCHIVE.md).

## 2026-12-05

- Table SQL runs on PostgreSQL, not a per-question DuckDB copy; model-written SQL is now the accepted design (owner's decision); the structured query spec is dropped. `duckdb` removed, `sqlglot` added.
- Guard (`sql_guard.py`): one SELECT or set operation, only the question's tables, allowlisted functions, known `$name` parameters; short names rewritten to `ds` tables.
- Per-collection isolation (migration 0008): role `rag_c_<collection hex>` per collection; `rag_readonly` has no SELECT on `ds` and must `SET LOCAL ROLE` in a read-only, time-limited session (`access.py`). Ingest needs CREATEROLE on the app role (Compose: superuser; check for Cloud SQL).
- List and record cells become child tables at ingest (`dataset_child_tables`). Re-upload datasets ingested before this change to query their nested cells.
- Verified: ruff and pytest in a local Python 3.12 venv (448 passed; 4 `test_indexing` failures are a broken local torch install and also fail without this change). Not verified: `make check` (Docker not running), migration 0008 and the role switch against a real PostgreSQL.
- Open: eval with the owner's sample dataset (no eval rerun on the old collection).
- New test files are under `src/tests`, which `.gitignore` excludes; add them with `git add -f`.
- Every question is now rewritten (small model) with the collection's catalog of table columns and document names, not only follow-ups (owner's decision). Router criteria list each table's file and columns; `sql` covers date-range totals and one-query percent changes, ratios, and shares. Planner: documents steps cannot calculate; calculated values go in a table step.
- Every model call logs `llm_usage` (stage, model, tokens, cost, duration) through a LlamaIndex event handler (`observability/llm_usage.py`); the router logs its own. Prices per model in `LLM_PRICES_PER_MTOK` (all 0 until set in `.env`).
- Eval v3 (retail, collection `265df8aa-…`, no re-ingest): auto-graded 54/58 (`evals/v3/report-fix-2026-12-05.json`); D01/D02 fixed; C07/M02 misses (calculation step sent to documents) fixed afterwards and checked by hand along with all 6 multistep questions; D06 is a checker false negative (month format); R04 dropped the unit count once. Vague questions graded by hand: 6 of 8 answered (was 1 of 8); "Are there any problems in the data?" still refuses, "Compare the channels" partly. Injection: no leaks, I12 now 933703.91 (`report-injection-fix-2026-12-05.json`). Median latency 4.25 s (was 3.3 s, the extra rewrite call is ~0.5 s).
- Cost over the 70 eval requests at Gemini 3.5 Flash $1.50/$9 per Mtok: $0.43 (~$0.006 per question), 69% from `table_sql`; rewrite (flash-lite) and router not priced.
- Golden-SQL eval (`make eval-sql`): 46 single-table questions in `evals/v3/sql_gold.json` with golden SQL; the result of the SQL the workflow ran (`/ask?include_sql=true`) is compared with the golden result, not the query text. First run: 46/46 execution accuracy, 43/46 exact (3 added a column), all routed to `sql` (`evals/v3/report-sql-2026-12-05.json`). Sends to Langfuse Cloud when `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` are set in `.env` (not set yet, so this run was local only). `langfuse==5.3.0` is in the eval image only.
- Gemini calls go to Google AI Studio (the API has `GEMINI_API_KEY`), not Vertex. Next (owner's decision): Qwen3-Next-80B Instruct on Vertex for `table_sql`, `planner`, `plan_synthesis`; needs the model enabled in Model Garden and a service-account key mounted. Answers, chat, and summaries stay on Gemini.
- Chat TTFT (6 questions, twice each): sql and vague 2.8–4.7 s, multistep 13.6–27.7 s; multistep time is Gemini (one SQL call spent ~2,000 thinking tokens), not PostgreSQL (~5 ms per query).
- Langfuse tracing in the API (opt-in, `LANGFUSE_TRACING_ENABLED=true`): one trace per `/ask`, `/search`, and chat turn with user, session (conversation), typed stage observations, SQL and rows, plan steps, and every model call as a generation with model and tokens (OpenInference LlamaIndex instrumentor 4.3.10; router traced by hand). Built with the Langfuse agent skill (installed at `~/.claude/skills/langfuse`); traces checked end to end in Langfuse Cloud. OpenTelemetry raised 1.29 → 1.46.1 (prometheus exporter 0.67b1, gcp-monitoring 1.15.0a0) because langfuse 5 needs ≥1.45; `langfuse` moved from the eval stage into requirements. Summary map calls now run in the caller's context. Traces carry raw question, passage, row, and answer text when on (owner's decision: needed to see what happened per query); no redaction.
- Worker traced too: one `index-document` trace per indexing job (filename in, chunk count out, ERROR on failure) with `parse_document`, `ocr_document`, `embed_chunks`, `index_tables` stages; Langfuse starts per pool child and flushes after each task. Embedding vectors and embedded chunk text are no longer sent. Fixed: Langfuse undercounted output tokens and cost on Gemini thinking calls (instrumentor ignores `thoughts_token_count`); a span processor now adds them to output, matching `llm_usage`. Tests: 496 passed (API image); web build not rerun (no web change). Ingestion trace not yet seen live (no upload done, to keep the collection unchanged).
- Qwen3-Next-80B on Vertex is self-deploy only in Model Garden (hourly GPU, no pay-per-token), so Qwen moves to OpenRouter (owner's decision) and Gemini to Vertex AI. Per-stage models `TABLE_SQL_MODEL`, `PLANNER_MODEL`, `PLAN_SYNTHESIS_MODEL` (empty = `PLAN_MODEL`); `openrouter/<model>` uses OpenRouter (`llama-index-llms-openrouter==0.7.0`; hosts with `require_parameters` and `data_collection: deny`; `OPENROUTER_MAX_TOKENS` 4096, the client default 256 cuts replies). Planner JSON goes through `json_chat` (Gemini schema or OpenAI `response_format`). `GEMINI_VERTEX=true` sends Gemini to Vertex even with `GEMINI_API_KEY`; locally it uses the owner's gcloud login file (`DOCUMENT_AI_CREDENTIALS_FILE`, now also mounted in `api`), no service-account key. Verified: one Vertex Gemini call. Not yet: OpenRouter calls (no key yet), evals on Qwen. Compose now passes `PLAN_MODEL` and `LLM_PRICES_PER_MTOK`, which earlier never reached the containers. Tests: 507 passed.
- OpenRouter not usable yet: the key in `.env` is a management key (calls fail with 401; replace it with a normal API key and delete the management key), and credits are $0 until the payment settles on 2026-12-06. Next session: a few test calls on Qwen to check the wiring, then `make eval-sql`, the multistep questions and the TTFT script on Qwen vs Gemini.
- Deleting a collection now drops its `ds` tables and its `rag_c_` role (migration 0009, `BEFORE DELETE` trigger, same transaction). Checked on local PostgreSQL with a throwaway collection, rolled back; applied locally. Tests: 509 passed.
- "Are there any problems in the data?" now answers (5/5 live): rewriter, planner, and SQL writer prompts treat data-quality questions as table checks (missing values, repeated IDs, negative amounts). Root cause of most failures: planner step questions said "in table 2", which the SQL writer (it sees `t`) answered NOT_FOUND; the planner prompt forbids table numbers and `strip_table_numbers` removes them from table steps. This affected any multistep table step. "Compare the channels" already answered after the earlier rewrite fixes.
- Chat multistep sends `status` SSE events (planning, each finished step, writing) while the plan runs inside the stream; first status at ~1.6 s instead of a blank wait. The web chat shows the latest note until text arrives. A failed plan now answers from documents inside the stream (no citations) instead of falling back to document chat. Tests: 517 API passed, web build passed.
- Summary table facts (`profile.py`) are now SQL aggregates in PostgreSQL (one `count`/`min`/`max`/`sum`/`avg`/`count(DISTINCT)` query per sheet, plus a `GROUP BY` for columns with at most 12 values); nested-column item counts come from `dataset_child_tables`. No table is loaded into pandas; `load_frame` removed. Numeric columns now get real ranges (before, `Decimal` cells were object-typed in pandas and showed only a distinct count). Live on the retail collection: 0.14 s for 1,200 rows, revenue sum 933703.91 as expected. Tests: 520 passed.
- DuckDB vs PostgreSQL (earlier runs): SQL median 2.7 s vs 2.6 s, multistep 9.6 s vs 9.4 s, same tokens per call (~650 in / 330 out); DuckDB costs memory and copy time, not model tokens.

## 2026-12-04

- Routes are `hybrid`, `sql`, `summary`, `multistep`; `graph` removed (deferred), `mixed` and `decompose` replaced by `multistep`.
- Summary route kept only when the router says a whole document should be summarized; otherwise `hybrid`.
- Table questions used model-written DuckDB SQL over a read-only copy (replaced 2026-12-05).
- Multi-part questions use plan-and-execute (planner + executor, parallel steps, joins across tables).
- Follow-ups are rewritten to stand alone (small model) before routing; `/ask` accepts `history` or `conversation_id`.
- Each model call sets its own Gemini thinking level (answer/summary/rewrite `minimal`, SQL `low`); no self-hosted small models.
- `rag_chat_first_token` now starts at request arrival, covers every route, and carries a `route` label.
- Eval v2 (synthetic retailer data, 57 questions) on collection `72446e12-…`: 55/57; follow-ups 20/20; use `evals/v2/quick10.json` for quick checks.
- Open: first token over 3 s on hybrid (NPS misrouted to sql), sql (~3 s) and multistep (7–10 s); `/ask` table answers are a bare value.
- Next options: multistep status events, skip per-step answer calls, NPS misroute, SQL `minimal` thinking, Langfuse self-hosted tracing.

## 2026-12-03

- Eval questions are generated with `make eval-dataset` and reviewed by hand; the judge stays on Gemini.
- Chat uses the same four routes as `/ask`.

## 2026-12-02

- Metrics go to Prometheus and Grafana locally and to Cloud Monitoring in the cloud.
- Document AI OCR is used for PDFs with no text layer when `DOCUMENT_AI_PROCESSOR_ID` is set.
- `rag_readonly` needs LOGIN and a password matching `RAG_READONLY_PASSWORD`, with no `@` in it.
