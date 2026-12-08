# Changelog

Read at the start of every session. One line per decision. Full details, measurements, and older history are in [ARCHIVE.md](ARCHIVE.md).

## Current decisions

- **Framework:** stock LlamaIndex; NeMo Guardrails is the one exception. Every stage model is Gemini (OpenRouter removed), on Vertex (`GEMINI_VERTEX=true`); small model for rewrites, memory, graph extraction, guard rails, and summary focus; thinking level `low` everywhere.
- **Routing:** one typed TypeSafe call picks `hybrid` (a separate multihop yes/no turns up the graph weight), `sql` (every tables-only question, may join a second table), `summary`, `multistep` (document + table only), or `off_topic` (refused unsearched at ≥ 0.9); a `broad` choice is `hybrid` with spread search. Only follow-ups are rewritten; a first question makes no rewrite call.
- **No document fallback:** a failed table query, plan, or summary returns HTTP 502 / chat `error`; a busy router is retried (4 retries, 1–8 s backoff) and then returns 503, an unusable router answer 502, never `hybrid` (owner, 2026-12-08). Greetings, thanks, and goodbyes get a polite fixed reply (`small_talk`, no model call).
- **Tables:** CSV/XLSX/XLS/JSON become typed PostgreSQL tables plus one table card per sheet for search (never rows, never summaries, never the graph). Table SQL is model-written, checked by the guard, and run under per-collection roles (CLAUDE.md).
- **Summaries:** `SummaryIndex` + `tree_summarize` over every chunk at question time; a plain "summarize X" is served from `document_summaries` (migration 0012, identity = chunk texts + model + `SUMMARY_VERSION`). Summary tree and GraphRAG global search are removed.
- **Retrieval:** weighted reciprocal rank fusion (`RETRIEVAL_RRF_K` 60) of vector 0.3 + BM25 0.7 (rechecked 2026-12-08: best of 0.3/0.7, 0.5/0.5, 0.7/0.3) (+ graph branch when its weight > 0), rerank 40, keep 20, neighbors ±1, 24k-char cap (16k in Compose). PDF tables are chunked as Markdown with headers.
- **OCR:** Document AI only; Docling runs with OCR off.
- **Prompts and limits:** all prompt text in `rag/prompts/prompts.py` (`FORMAT_RULE` light Markdown, `OFF_TOPIC_RULE`, `ATTRIBUTION_RULE`, `HEDGING_RULE`); all limits and per-stage timeouts in `config/settings.py`.
- **Guard rails:** question rail, `/ask` answer rail (not on `summary`), leak check on every answer, ingest injection scan; a rail failure never fails a request.
- **Observability:** every model call logs `llm_usage` (prices in `LLM_PRICES_PER_MTOK`); Langfuse tracing is opt-in and carries raw text (owner's decision).
- **Code style:** function parameters packed to 100 chars; no `ruff format`.
- **MCP:** the tools are served over streamable HTTP to QueryMesh (`mcp` Compose service, `http://mcp:8765/mcp` on the `rag-mcp` network; owner, 2026-12-08); it calls the HTTP API, checks the `Host` header, and has no sign-in of its own (local network only). `.mcp.json` and `make mcp-install` removed; `ingest_file` limited to `MCP_UPLOAD_DIR`.

## Open items

- `rag_readonly` login is manual: every fresh database needs `ALTER ROLE rag_readonly LOGIN PASSWORD …` (README Setup step 3); password must not contain `@`. Possible fix, not built (owner: log only): `db/migrate.py` sets it from `READONLY_DATABASE_URL` with psycopg `sql.Literal`.
- Clean-eval fixes (2026-12-07) are not rerun live on the affected rows.
- Router changed to one typed choice: routing eval not run (owner said wait).
- Graph: no graph-off control on the 38 multihop questions; multihop p50 16–22 s vs the 9.3 s budget; similarity cutoff for seed entities.
- Eval collection `bd501bcb-…`: the 4 documents from 2026-12-05 predate whole-document `chunk_index`; rerun summaries on a fresh collection without the scans, 2 passes, subagent hand check (owner asked to wait). Existing table files and scans need a reingest to get table cards and Document AI.
- Mixed PDFs (text + scanned pages) keep only their text pages.
- Old `:Community` nodes are left in Neo4j, unread (deleting them needs the owner's OK).
- `docs/images/architecture.svg` shows milestone 1 and is no longer linked; the README draws the architecture in Mermaid.
- New test files under `src/tests` need `git add -f` (`.gitignore` lists the folder). Nothing on this branch is committed since `6fff5c0`.
- Deferred: planner split fix for multi-part document questions, OCR bake-off, replacing OpenSearch with Neo4j, hosted (internet-facing) MCP with OAuth, small-collection full-text mode (docs/plan.md).

## Evals

- v4 (collection `bd501bcb-…`, `evals/v4/`): `make eval-v4-run` with `V4_PASSES=1`; `--no-judge`; a subagent grades rows by hand. Latest clean run `report-clean-20261207`: 114/135 after the hand check.
- Golden SQL: `make eval-sql` (default `v4/finance_gold.json`, 23/29 last run).
- RAGAS context recall and precision: `make eval-v4-ragas V4_RUN=<name>` (no model calls).

## 2026-12-08

- **Removed (owner):** the community-report broad route and collection communities (a `broad` choice is `hybrid` with spread search); the old eval runner and `evals/v2`, `v3` (v4, `eval-v4-ragas`, and `eval-sql` stay); project skills `make-check`, `changelog-entry`, `eval-compare`, `add-api-route`.
- **Router (owner):** `off_topic` refused unsearched at ≥ 0.9; tables-only questions are one `sql` query (may join a second table); multihop is its own choice; reindex keeps old chunks until the new ones are written; Jina rerank retries with backoff.
- **Module layout (owner):** observability in 3 files; `utils/`; `rag/routing/` routing only; one pipeline per route in `rag/services/`; graph search in `rag/retrieval/`; `rag/structured/` in 3 files; `rag/prompts/patterns.py`; constants moved to settings and prompts. Behavior unchanged; 787 API tests pass.
- **Bugs fixed:** CORS blocked the browser's DELETE (deleting a chat failed); a request that raised was never logged or counted; web answers showed `---` as text; the chat page never named its collection; the chat empty screen promised citations chat does not have. On screen (2026-12-08): the chat page grew to ~30,000 px with 740 saved conversations (grid row had no size), the sidebar's collection name collapsed to zero height, and the documents list sat below every conversation; fixed (row sized to the window, documents above conversations and closed by default). Also lighter answer headings, one sidebar scroll, favicon, loading state. README rewritten as a step-by-step guide (owner); the Makefile's default `PDF` now points at an existing demo file.
- **Later the same day (owner):** greetings, thanks, and goodbyes get a polite fixed reply (`small_talk`, no model call); a busy router is retried (4 retries, 1–8 s backoff) and then fails with 503, never document search; chat sidebar gets per-chat Download and Delete and "Export all"; MCP served over streamable HTTP for QueryMesh; README rewritten as a full project overview with Mermaid diagrams and results. Chat shows progress while waiting: timed client labels ("Reading your question", "Searching your documents and tables", "Still working on it") with animated dots, then server `status` events ("Found N passages in M documents · writing the answer", "Writing the summary of X"); checked on screen.
- **Eval `ragas-20261208`** (1 pass, no judge, 20 chat; subagents hand-graded the 75 free-text rows against full passages): 135/155 (87%); route accuracy 100%, evidence recall 0.98, hand faithfulness 0.96; RAGAS recall 0.92, precision 0.55; first token p50 8.7 s, p95 43.5 s; $0.015/question. Weak: multihop 18/28, broad 14/21 (missing reference claims, not invented ones). One Jina TPM 429 on BRD11, passed on rerun.
- **Open:** N021 shows "0 pound note" for "£100 note" (the £ control-character bug); BRD03 is a retrieval miss (full refusal); the Mermaid diagrams in the README were not rendered locally; the phone layout is not checked on screen.
