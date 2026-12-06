# Changelog

Read at the start of every session. One line per decision. Details are in [ARCHIVE.md](ARCHIVE.md).

## 2026-12-06 (session end)

Work stopped here by the owner; resume tomorrow. Nothing is committed (branch `feature/postgres-sql-tracing-openrouter`). `make check` passed at the end (628 tests).

- **GraphRAG built (owner's decision):** Neo4j holds the knowledge graph only (entities, relations, chunk links; chunk text and vectors stay in OpenSearch). `rag/graph/`: `build.py` (extraction with the small model, entity names embedded, chunk-to-entity links, identity so unchanged documents are not rebuilt), `search.py` (third branch in `fused_search`), `communities.py`, `global_search.py`. Settings: `RETRIEVAL_GRAPH_WEIGHT` 0 (off), `RETRIEVAL_GRAPH_MULTIHOP_WEIGHT` (0.5 in `.env`), `GRAPH_ENABLED` false (the only gate on building graphs after upload; `make graph COLLECTION_ID=… DOCUMENT_IDS=…` backfills). Graphs exist for the novel (485 chunks, 2,032 entities) and one 2-chunk document only.
- **Router and routes:** the router returns a `multihop` flag; multihop document questions go to `hybrid` with the graph branch (more candidates, higher weight); planner and executor stay for table and mixed questions. `/ask` and chat share the route code. Langfuse spans: `graph_search`, `graph_global_map`, `graph_global_reduce`, `graph_community` usage. Not checked on a live trace.
- **Multihop result (graph on, 38 questions):** novel_multihop 20/28 (71%, was 36%), novel_hard 9/10, evidence recall 0.85. No graph-off control with the new router, so the share from the graph is unmeasured. Latency p50 16-22 s, over the 9.3 s budget. Failed: H01, N011, N013, N015, N016, N022, N023, N025, N028.
- **Guard fixes:** `guard_blocked` is logged with its rail. The model output rail now skips the summary route (it read whole-document summaries as file dumps; the leak check still runs). A lock stops two first requests building the rails at once (cause of `guardrail_failed ValueError` assumed, not reproduced).
- **Summary timeout fix:** summary answers had the 30 s default timeout and fell back to hybrid after three retries. New `SUMMARY_ANSWER_TIMEOUT_MS` 120000.
- **Global search for summaries (Microsoft style, `GRAPH_GLOBAL_SEARCH=true` in `.env`):** Louvain communities (networkx) per document, one small-model report each (passages read from the OpenSearch chunks, document position stored), a parallel map call per report, one merge call. 40 communities for the novel built in about 20 s. Documents without communities keep the summary tree.
- **Summary eval (7 questions):** tree after fixes 3/7 (coverage 0.78); global search 3/7 (coverage 0.62). SUM03 ("how it ends") fell to 0.33; SUM04 (IRS PDF, no graph) timed out and fell to hybrid; SUM07 (handwritten OCR) 0. Run took 21 min with five Vertex 504 DEADLINE_EXCEEDED errors and no 429 quota errors; the owner suspects free-trial GCP limits (unconfirmed).

## Next (tomorrow)

1. Time one small-model call at 1, 4 and 8 parallel to see whether Vertex throttles the map step; lower `GRAPH_GLOBAL_WORKERS` if it does. Find why the tree answer for the IRS PDF still timed out.
2. Improve global search: add the document's last chunks to the merge step (the "ending" question); build graphs for the IRS PDF and CSV (size the calls first).
3. Decide on dropping the TreeIndex (tables, builder, migration 0010) only if global search wins the 7 summary questions; keep it until then.
4. Run a graph-off control on the 38 multihop questions to measure what the graph adds; cut multihop latency toward the 9.3 s budget; investigate 2 `graph_branch_failed` events; add a similarity cutoff for graph seed entities.
5. Docs: `docs/plan.md:64`, `docs/architecture.md:127`, the routing note in CLAUDE.md (graph is no longer deferred), `.env.example` TYPESAFE route comment.
6. Deferred: router relabeling of 148 questions, planner split fix (multi-part document questions), M2b entity metadata, OCR bake-off (Lincoln loses "$100"; Einstein drops address and date), replacing OpenSearch with Neo4j, OpenRouter key (management key returns 401), RAGAS review in `evals/v4/review.md`.

## Current decisions

- Build on stock LlamaIndex; NeMo Guardrails is the one exception. Small models for extraction, summaries and rewriting; every Gemini call thinks at `low`. Models run on Vertex (`GEMINI_VERTEX=true`); Qwen via OpenRouter is optional per stage.
- Table SQL is model-written and runs on PostgreSQL through the guard and per-collection roles (CLAUDE.md). Re-upload datasets ingested before child tables. Deleting a collection drops its `ds` tables and role.
- Every question is rewritten with the collection's catalog; every model call logs `llm_usage` (prices in `LLM_PRICES_PER_MTOK`).
- Guardrails (`app/guardrails/`): question rail, `/ask` output rail (not on the summary route), leak check on every answer, ingest scan; failures never fail a request.
- Retrieval: vector + keyword (+ graph) fused, rerank 40, keep 20, neighbors. Spreadsheets over 1,000 rows get an overview chunk per sheet.
- Summary tree (migration 0010, `make summary-trees`) stays as the fallback until global search wins.
- Langfuse tracing is opt-in (`LANGFUSE_TRACING_ENABLED`); traces carry raw text (owner's decision).
- Docling chunks carry `chunk_index`; re-upload older Docling documents. New test files under `src/tests` need `git add -f`.

## Evals

- v4 (collection `bd501bcb-…`, `evals/v4/`, 148 questions): `ops/v4_eval.py`, `ops/v4_report.py`; run with `V4_PASSES=1`. Subsets: `summary-subset.json` (7), `graph-multihop-subset.json` (38). Rescored baseline 103/148 (69.6%). Reports from today: `report-mh-graph-on.json`, `report-sum-global.json` (and `sum-fixedtree`, `sum-guardfix`, `sum-timeoutfix`, `sum-railfix`).
- Golden SQL: `make eval-sql SQL_GOLD=v4/finance_gold.json` (20/29 at baseline, 23/29 on the later rerun). v3 retail 46/46.
- Standing notes: metrics on Prometheus/Grafana locally; Document AI OCR needs `DOCUMENT_AI_PROCESSOR_ID`; `rag_readonly` needs LOGIN and a password matching `RAG_READONLY_PASSWORD` with no `@`.
