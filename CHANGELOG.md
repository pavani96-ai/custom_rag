# Changelog

Read at the start of every session. One line per major decision. Details are in [ARCHIVE.md](ARCHIVE.md).

## 2026-12-04

- Routes are `hybrid`, `sql`, `summary`, `multistep`; `graph` removed (deferred), `mixed` and `decompose` replaced by `multistep`.
- Summary route kept only when the router says a whole document should be summarized; otherwise `hybrid`.
- Table questions use model-written DuckDB SQL over a read-only copy (temporary; replace with a structured query spec before production).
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
