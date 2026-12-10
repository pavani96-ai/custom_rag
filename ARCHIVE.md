# Archive

Older session history, summarized on 2026-12-09 (owner: drop what is no longer used). Claude reads this file only when a task needs earlier context; it is not loaded at session start. Current decisions and open items are in [CHANGELOG.md](CHANGELOG.md). The SessionEnd hook appends dated CHANGELOG sections below the last heading.

## Evidence behind decisions that still stand

### Retrieval
- **Why multihop failed at baseline:** the answer model saw 5 chunks (hard-coded), no neighbors. Fixed by `RERANK_CANDIDATES` 40, `ANSWER_TOP_K` 20, `RERANK_MIN_SCORE` 0, `ANSWER_CONTEXT_MAX_CHARS` 16000, neighbor chunks, and prompt caching with the question last.
- **Neighbors:** `NEIGHBOR_TOP_N` 10 and `NEIGHBOR_CHUNKS_MULTIHOP` 1 came from a grid; wider windows pushed gold passages out.
- **Weighted RRF instead of min-max (2026-12-07):** on 20 multihop questions at 40 candidates, gold chunks in the top 20 went 20/40 → 23/40 (H01, N009, N014 gained, none lost); graph weight 1.0 gave 21/40; 100 candidates was rejected for rerank cost.
- **Graph branch (2026-12-06):** novel multihop 20/28 (was 10/28), novel hard 9/10. No graph-off control was run. Weights could not fix the remaining misses; splitting the question into parts and searching each did (2026-12-08).
- **Spread search** for cross-document questions: documents reached went 42 → 79 in the grid. Document titles (`TitleExtractor`, migration 0013) feed the router's document filters.
- **Query time:** BM25 gets the raw question; the graph seeds by embedding similarity; no keyword or entity extraction.
- **Reindex keeps old chunks** until the new ones are written (stable IDs overwrite; only the earlier run's unused IDs are deleted; a failed write removes only the new IDs), so a failed reindex never empties a document. An unreadable table file keeps its cards.
- **Rerank retry:** Jina 429s (`RuntimeError` "rate limit" from `JinaRerank`), timeouts, and dropped connections retry through `utils/retry.py` (`RERANK_RETRY_ATTEMPTS` 4, `RERANK_RETRY_BASE_S` 5, doubling with jitter).

### Routing
- **One typed call** (route + table + join table + document + multihop + injection choices). A route label cannot see the document choice: a router-only replay of the 155 v4 questions labelled 56 real questions `off_topic`. Listing the text documents in the off_topic criterion and refusing only at confidence ≥ 0.9 gave 0 false refusals (real off-topic rows 0.83–1.00, 8/10 refused at the router).
- **Multihop is its own choice**, not a route label: as a label it split `hybrid`'s probability (confidence 0.18–0.47). Flag on 19/28 novel_multihop (was 9).
- **Tables-only questions are one `sql` query** (a second table may be joined): table_multihop was 13/13 on `sql`, and it saves the plan, step, and synthesis calls.
- **Injection check inside the router:** 14/14 injections caught, 0/141 false alarms on the 155 eval questions, router call median 0.27 s. The separate NeMo question rail cost 3–5 s per answer.
- **Rewrite follow-ups only:** 28 first-question rewrites in 72 h changed nothing and cost a median 2.6 s each.
- **No document fallback:** a failed table query, plan, or summary is HTTP 502; a busy router retries 4 times (1–8 s backoff), then 503.
- **Planner lesson:** step questions must not name table numbers ("in table 2"); the SQL writer sees only its own table and answered `NOT_FOUND`.
- **Timeouts:** flash calls past 30 s came back as Vertex 504s. Planner, table SQL, and synthesis use 60 s (`PLAN_TIMEOUT_MS`, `TABLE_SQL_MODEL_TIMEOUT_MS`, `SYNTHESIS_TIMEOUT_MS`); LlamaIndex already retries 3 times within that.

### Tables and SQL
- **Model-written SQL on PostgreSQL (owner, 2026-12-05):** guard (`sql_guard.py`), per-collection roles (migration 0008: `rag_c_<collection hex>`, `rag_readonly` has no SELECT on `ds`, `SET LOCAL ROLE` in a read-only, time-limited session), and a trigger that drops a collection's `ds` tables and role on delete (migration 0009). List and dict cells become child tables at ingest.
- **PostgreSQL vs the old DuckDB copy:** SQL median 2.6 s vs 2.7 s, multistep 9.4 s vs 9.6 s, same tokens per call; DuckDB cost memory and copy time only.
- **Table cards, not row chunks:** the eval CSV (5,575 rows) went from 1,762 row chunks (about 30 min of embedding, 60% of the index) to 48 chunks in 5.5 s. Search finds which table; SQL computes the numbers.
- **Golden SQL:** v4 finance gold 20/29 at baseline, 23/29 on the later rerun (`make eval-sql`).
- **Cost** (Gemini 3.5 Flash $1.50/$9 per Mtok): about $0.006 per question, 69% of it `table_sql`; prices live in `LLM_PRICES_PER_MTOK`.

### Summaries
- **`SummaryIndex` + `tree_summarize` over every chunk at question time:** one call when the document fits the model's context (`GoogleGenAI` reads `input_token_limit`; Vertex reports none for `gemini-3.5-flash`, so LlamaIndex assumes 200,000). A plain "summarize X" reads a stored generic summary (migration 0012 `document_summaries`; identity = chunk texts + model + `SUMMARY_VERSION`; stage `summary_focus` on flash-lite).
- **Why the alternatives lost:** the prebuilt summary tree scored 2–3/7 and global search 0/6 on the summary set; the 200-chunk cap made one summary invent the killer in the novel (0/5 claims after the cut). Nothing is stored ahead of time because collections change often.
- **Hand check of `report-sum10-prompts.json`:** failures are distortions, never invented facts (wrong comparisons from table numbers, figures credited to the wrong condition, dropped qualifiers); the hedging rule did not remove overstatements, and pass-to-pass variance is high. Prompt rules that came from it: keep the document's hedges, tie each date and rate to its rule, no outside knowledge (do not expand a ticker into a name).
- Summaries never cover table files (SUM05 miscopied figures and named companies not in the file).
- **Docling chunks carry their position in the document** (`chunk_index`); documents ingested before that have wrong within-page order and need a reingest.

### Ingestion and OCR
- **Document AI is the only OCR** (needs `DOCUMENT_AI_PROCESSOR_ID`; billed per page). RapidOCR read 509 characters of scraps from 7 pages of handwriting, which counted as "has text" and kept the file from Document AI. Known gap: a PDF mixing text and scanned pages keeps only its text pages.
- **PDF tables keep their headings:** Docling `HybridChunker` writes Markdown tables (`MarkdownTableProvider`, `repeat_table_header=True`); TableFormer stays ACCURATE (FAST garbled the header row). Applies to new ingests only.
- **Duplicates:** a unique partial index on `(collection_id, content_hash)` for unfailed documents (migration 0006); a racing insert returns the winner as `duplicate`. `POST .../documents/{doc}/retry` returns 409 when the document has chunks, is in progress, or its bytes are already indexed.
- **Upload types:** DOCX needs `docx2txt`, EPUB needs `EbookLib` and `html2text` (all pinned); IPYNB is not supported.

### Models and providers
- **Gemini on Vertex** (`GEMINI_VERTEX=true`), thinking `low` everywhere (owner). Measured: plan median 4.6 s (default thinking) vs 1.45 s (low); synthesis 1.26 s vs 0.55 s (minimal). Vertex 504s are not a billing problem (checked read-only 2026-12-06); a 403 `PERMISSION_DENIED` on 2026-12-05 was an outstanding balance. Stop and tell the owner on balance or quota errors.
- **Compose forwards only listed variables:** a new setting must be added to `ops/compose.yaml` or `.env` values never reach the containers (this hid five summary and graph settings for a day).
- **Eval judge** on OpenAI (`JUDGE_OPENAI_MODEL`, `OPENAI_API_KEY`, `llama-index-llms-openai==0.9.1`); only the offline eval calls OpenAI. Qwen on Vertex is self-deploy only (hourly GPU), so OpenRouter/Qwen was tried and then removed.

### Guardrails, MCP, observability
- **NeMo Guardrails 0.25.0** (`app/guardrails/`): `/ask` output rail (not on the summary route; it read whole-document summaries as file dumps), leak check on every chat answer, ingest scan. Installed `--no-deps` (`requirements-guardrails.txt`; fastembed pins `huggingface-hub<2`); needs `onnxruntime`. Rail failures never fail a request; a lock stops two first requests building the rails at once.
- **MCP:** `mcp==1.27.2` (the official SDK's FastMCP) because fastmcp 4.x conflicts with fastapi 0.115.6; 8 tools with read-only/destructive hints; `ingest_file` limited to `MCP_UPLOAD_DIR` (empty disables it).
- **Langfuse** is opt-in and carries raw text (owner's decision). It needs OpenTelemetry ≥ 1.45 (pinned 1.46.1); a span processor adds Gemini thinking tokens that the instrumentor ignores.
- **Metrics:** Prometheus 127.0.0.1:9090 (API exporter 9464, worker children 9464 + pool index), Grafana 127.0.0.1:3001 (`GRAFANA_ADMIN_PASSWORD` is read only when its volume is first created). The Cloud Monitoring exporter (alpha) has not run against GCP.
- **Other fixes kept for context:** CORS allows GET/POST/DELETE and the `authorization` header (a conversation delete failed its preflight before); a request that raised is logged and counted as 500; the chat sidebar and web fonts use Fontsource (`next/font/google` failed in the Docker build).

### QueryMesh (merged into this repo 2026-12-08)
- Agents reach the RAG over its HTTP API only; retrieval is the production RAG behind a thin client, so QueryMesh builds no Jina, Docling, or RRF code.
- Stays on GCP (GKE, Terraform, Vertex Gemini); the AWS EKS / Bedrock / cross-cloud-auth plan was dropped. Daily arXiv fetch runs on Celery beat, not Airflow.
- Supervisor + discovery, ingestion, retrieval, grader, synthesizer agents (`docs/plan.md`). FastMCP on streamable HTTP, A2A cards at `/.well-known/agent-card.json`.
- Cloud mode ID-token audience is the RAG's Google OAuth client ID (`RAG_ID_TOKEN_AUDIENCE`), not its URL. HTTP mocks use httpx `MockTransport`. Git auth in WSL goes through `gh` (the Windows credential manager cannot find `git.exe`).
- arXiv rules: sorted by last update, paging stops at the window, PDFs fetched by versioned ID, streamed with a size cap, checked for `%PDF-`, one call per 3 s including retries. A new arXiv version is a new RAG document and the old one is deleted when it is ready (needs a RAG document delete route; until then the old row is marked `superseded`).

## Evals

- **v4 (`evals/v4/`, 155 questions; ingestion data):** *The Red House Mystery* (Gutenberg), the SEC annual statements CSV (5,575 × 32, `FinzData/sec-financial-statements`), IRS Pub 15 (2026), research-paper PDFs, and two handwritten lecture-note PDFs (transcribed in `ground_truth_transcriptions.md`); the Lincoln letter and the novel summaries were dropped. Tools: `ops/v4_eval.py`, `ops/v4_report.py` (`usage`, `compare`).
- **Harness rules:** each finished row is appended to `report-<run>.partial.jsonl`, and rerunning the same command reuses rows without an error; 5xx rows rerun up to `V4_ERROR_RERUNS` 5 with 30/60/120 s waits; the judge grades against the source passages around the gold quotes and the reference answer is only a guide; key facts accept `a|b`; judge and generator refuse to run unless on Vertex. Run with `V4_PASSES=1`, `--no-judge`, and a subagent hand check of judge flags.
- **History:** baseline `20261206-0143-bef1251` 101/148 (68%), rescored 103/148 (69.6%), route accuracy 89%, p50 10.5 s, cost $2.68 (weak kinds: novel_multihop 7/28, summary 2/7, injection 11/15). Clean eval `report-clean-20261207`: 114/135 after the subagent check, 21 real errors, fixed by the 2026-12-07 entries. `fixes-off-20261208`: 76/82 graded vs 68/82 before. Latest latency baseline for the async/Neo4j comparison: `report-ragas-20261208.json` (sha 12cbc45). Baseline latency by route (crashed run, 239 requests): sql p50 6.6 s, hybrid 7.8 s, multistep 11.6 s; the rewrite step had the worst tail (p95 12 s).

## Tried and removed (do not rebuild without a new reason)

- **OpenSearch** (2026-12-09): Neo4j holds vectors, full-text, and the graph.
- **DuckDB table copy, pandas sandbox, `llama-index-experimental`, `polars`:** replaced by guarded SQL on PostgreSQL.
- **Summary tree (migrations 0010, dropped by 0011), GraphRAG global search, community reports, and the `broad` community route:** no better than `SummaryIndex`; `broad` is now spread search in `hybrid`. Old `:Community` nodes may remain in Neo4j, unread.
- **RapidOCR; Qwen/OpenRouter (`OPENROUTER_*`); NeMo question rail; `graph`, `mixed`, and `decompose` routes; `MultiStepQueryEngine`; the multi-query pipeline:** each replaced as described above.
- **Table row chunks and overview chunks; rewriting every question:** replaced by table cards and follow-up-only rewrites.
- **Old Ragas runner, `evals/v2`, `evals/v3`, `evals/milestone1`:** replaced by v4.

## Open from earlier sessions (not rechecked on 2026-12-09)

- `rag_readonly` is created `NOLOGIN` (migration 0007) and nothing sets its password: every fresh database needs `ALTER ROLE rag_readonly LOGIN PASSWORD …` once (matching `RAG_READONLY_PASSWORD`, which must not contain `@` because Compose puts it into the URL unencoded). Possible fix, not built: `db/migrate.py` runs the `ALTER ROLE` with `sql.Literal`. Cloud SQL needs CREATEROLE on the app role.
- `.gitignore` lists `src/tests`, so new test files need `git add -f`.
- Not built: Redis turn cache, leases and reconciler, web sign-in, Terraform and GKE, embedding drift and feedback metrics.
- QueryMesh: the RAG starts its own trace instead of continuing the incoming `traceparent` (needed for one end-to-end trace); the RAG document delete route.
- Docker Desktop bind-mount problems can leave `data/storage` unwritable; recreate the API and worker containers with `--force-recreate`.
