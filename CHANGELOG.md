# Changelog

Read at the start of every session. One line per decision. Full details, measurements, and older history are in [ARCHIVE.md](ARCHIVE.md).

## Current decisions

- **Framework:** stock LlamaIndex; NeMo Guardrails is the one exception. Every stage model is Gemini (OpenRouter removed), on Vertex (`GEMINI_VERTEX=true`); small model for rewrites, memory, graph extraction, guard rails, and summary focus; thinking level `low` everywhere.
- **Routing:** one typed TypeSafe call picks `hybrid` (`multihop` label = hybrid with graph weight), `sql`, `summary`, `multistep`, or `broad` (trial, `GRAPH_BROAD_ROUTE`). Only follow-ups are rewritten; a first question makes no rewrite call.
- **No document fallback for tables:** a failed table query, plan, or summary returns HTTP 502 / chat `error`; an unknown route falls back to `hybrid`.
- **Tables:** CSV/XLSX/XLS/JSON become typed PostgreSQL tables plus one table card per sheet for search (never rows, never summaries, never the graph). Table SQL is model-written, checked by the guard, and run under per-collection roles (CLAUDE.md).
- **Summaries:** `SummaryIndex` + `tree_summarize` over every chunk at question time; a plain "summarize X" is served from `document_summaries` (migration 0012, identity = chunk texts + model + `SUMMARY_VERSION`). Summary tree and GraphRAG global search are removed.
- **Retrieval:** weighted reciprocal rank fusion (`RETRIEVAL_RRF_K` 60) of vector 0.3 + BM25 0.7 (+ graph branch when its weight > 0), rerank 40, keep 20, neighbors ±1, 24k-char cap (16k in Compose). PDF tables are chunked as Markdown with headers.
- **OCR:** Document AI only; Docling runs with OCR off.
- **Prompts and limits:** all prompt text in `rag/prompts/prompts.py` (`FORMAT_RULE` light Markdown, `OFF_TOPIC_RULE`, `ATTRIBUTION_RULE`, `HEDGING_RULE`); all limits and per-stage timeouts in `config/settings.py`.
- **Guard rails:** question rail, `/ask` answer rail (not on `summary`), leak check on every answer, ingest injection scan; a rail failure never fails a request.
- **Observability:** every model call logs `llm_usage` (prices in `LLM_PRICES_PER_MTOK`); Langfuse tracing is opt-in and carries raw text (owner's decision).
- **Code style:** function parameters packed to 100 chars; no `ruff format`.
- **MCP:** local stdio server over the HTTP API (`src/app/mcp/`, `make mcp-install`); `ingest_file` limited to `MCP_UPLOAD_DIR`.

## Open items

- `rag_readonly` login is manual: every fresh database needs `ALTER ROLE rag_readonly LOGIN PASSWORD …` (README Quick start step 3); password must not contain `@`. Possible fix, not built (owner: log only): `db/migrate.py` sets it from `READONLY_DATABASE_URL` with psycopg `sql.Literal`.
- Clean-eval fixes (2026-12-07) are not rerun live on the affected rows.
- Router changed to one typed choice: routing eval not run (owner said wait).
- `broad` route not measured: needs graphs for the eval documents and broad/thematic questions; keep it only if it wins.
- Graph: no graph-off control on the 38 multihop questions; multihop p50 16–22 s vs the 9.3 s budget; similarity cutoff for seed entities.
- Eval collection `bd501bcb-…`: the 4 documents from 2026-12-05 predate whole-document `chunk_index`; rerun summaries on a fresh collection without the scans, 2 passes, subagent hand check (owner asked to wait). Existing table files and scans need a reingest to get table cards and Document AI.
- Mixed PDFs (text + scanned pages) keep only their text pages.
- `docs/images/architecture.svg` shows milestone 1; the Makefile's default `PDF` (`Transformer_Theory_Notes.pdf`) does not exist.
- New test files under `src/tests` need `git add -f` (`.gitignore` lists the folder). Nothing on this branch is committed since `6fff5c0`.
- Deferred: planner split fix for multi-part document questions, OCR bake-off, replacing OpenSearch with Neo4j, hosted MCP (HTTP + OAuth), small-collection full-text mode (docs/plan.md).

## Evals

- v4 (collection `bd501bcb-…`, `evals/v4/`): `make eval-v4-run` with `V4_PASSES=1`; judge on OpenAI (`JUDGE_OPENAI_MODEL`) or AI Studio (`JUDGE_AI_STUDIO`); hand-check judge flags with a subagent before reporting. Latest clean run `report-clean-20261207`: 114/135 after the hand check.
- Golden SQL: `make eval-sql SQL_GOLD=v4/finance_gold.json` (23/29 last run); v3 retail 46/46.

## 2026-12-07

- **Rank fusion (owner):** branches merge by weighted RRF instead of min-max scores. Measured on 20 multihop questions at 40 candidates (same rerank cost): gold chunks in the top 20 went 20/40 → 23/40 (H01, N009, N014 gained, none lost); graph weight 1.0 gave 21/40; raising candidates to 100 was rejected for rerank cost.
- **Db wrapper (owner):** all SQL goes through `Db` (`db/database.py`: `query`, `query_one`, `query_value`, `query_table`, `execute`, `copy_rows`, `transaction`), rows as dicts by column name; every `conn`/cursor call site converted, including the table-SQL path (`collection_session` yields a `Db`; `readonly_connection` → `readonly_db`). One `search_client` opens OpenSearch. Hardcoded limits moved to settings with unchanged defaults (OpenSearch timeouts, `TABLE_SQL_WORK_MEM`, embed rate-limit retries, guard-rail pools and cache, Celery retries, broad map timeout, communities delay; the read-only connection's 15 s timeout now follows `TABLE_SQL_TIMEOUT_MS`). `fingerprint` / `fingerprint_parts` (`utils/fingerprint.py`) replace direct `hashlib`; tests pin the graph, community, and summary identities to their old digests.
- **Style review (owner):** 752 functions, median 8 lines, none over 40; `_helper` use kept. Merged the duplicated streaming helpers into `llm_usage.stream_text` (executor, broad route), removed a dead `_stream_deltas` in `summary.py`, made `summary_llm` public (imported by `broad_search`). Open: `api/question_router.py` (684 lines, 33 helpers) could split per route.
- **Clean-eval fixes (owner):** no document fallback for table answers or plans (502); off-topic refusal; 60 s timeouts for planner, table SQL, and synthesis; SQL rules (no unasked join or filter, keep rows with a missing value); attribution and summary credit rules; stored generic summaries (migration 0012).
- **v4 eval judge (owner):** grades against the source passages around the gold quotes; 5xx rows rerun up to `V4_ERROR_RERUNS`; gold fixes for F04, U07, M03, N011/N012/N047.
- **Docs synced with the code (owner):** README rewritten for new users and reviewers; architecture.md, plan.md, CLAUDE.md, and `.env.example` brought in line with the code; CHANGELOG summarized, full text moved to ARCHIVE.
- **Table cards, not row chunks (owner):** eval CSV went from 1,762 row chunks (~30 min of embedding) to 48 chunks in 5.5 s.
- **Rewrite follow-ups only (owner):** 28 first-question rewrites in 72 h changed nothing and cost a median 2.6 s each.
- **No table summaries (owner):** the summary route lists only text documents; SUM05 dropped from evals.
- **Router: one typed choice (owner):** route label + table + document as `RouteAnswers`; yes/no scores removed.
- **Prompts in `prompts.py`, limits in `settings.py` (owner);** `access.py` moved to `db/dataset_access.py`; dead helpers removed.
- **OpenRouter removed (owner);** `llama-index-llms-openai` pinned for the offline judge only.
- **Formatting:** light Markdown in answers (`FORMAT_RULE`); PDF tables chunked as Markdown with repeated headers.
- **Summary route:** `SummaryIndex` at question time; summary tree, per-document communities, and global search removed (migration 0011).
- **Broad route on trial (owner)** and **MCP server (owner)** added.
- **RapidOCR removed (owner):** it read handwriting scraps that kept scans away from Document AI.
- **Eval data:** novel summaries and the Lincoln letter dropped; two handwritten lecture-note PDFs added; CSV reference sums with `Decimal`.
- **Web UI redesign:** new fonts and layout, Add files, Reindex, Download (Markdown), Delete conversation.

## 2026-12-06

- **GraphRAG built (owner):** Neo4j graph as a third retrieval branch; novel multihop 20/28 (was 10/28), novel hard 9/10.
- **Guard rail fixes;** `SUMMARY_ANSWER_TIMEOUT_MS` 120 s; Compose now forwards the graph and summary settings.
- **Vertex 504s are not a billing problem** (billing checked read-only).
