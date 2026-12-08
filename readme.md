# Private Document Workspace — production-grade RAG

Upload PDFs, Word files, slides, scans, spreadsheets, and JSON into a private collection, then ask questions in a chat. Answers from documents cite the exact passages and pages they used, and answers from tables are computed with SQL rather than guessed.

## Prerequisites

- Docker and Docker Compose.
- A **Jina** API key (embeddings and reranking) and a **Gemini** API key from Google AI Studio, or a Google Cloud project for Vertex AI.
- Optional: a **TypeSafe** key for the question router (without it every question uses document search), and a Document AI processor for scans.
- On Linux or WSL, OpenSearch needs a larger memory map limit:

```bash
sudo sysctl -w vm.max_map_count=262144
```

Expected: the command prints `vm.max_map_count = 262144`.

## Setup

1. Create `.env` from the template:

```bash
make env
```

Expected: `.env` exists. Open it and set `POSTGRES_PASSWORD`, `RAG_READONLY_PASSWORD` (no `@` or other URL-special characters), `JINA_API_KEY`, `GEMINI_API_KEY`, `NEO4J_PASSWORD`, and `GRAFANA_ADMIN_PASSWORD`. Never commit `.env`.

2. Start the stack:

```bash
make up
```

Expected: the images build, the services start, and pending database migrations are applied.

3. Enable the read-only login for table questions (one time). Use the password you set as `RAG_READONLY_PASSWORD` in `.env`:

```bash
docker compose --env-file .env -f ops/compose.yaml exec postgres \
  psql -U rag -d rag -c "ALTER ROLE rag_readonly LOGIN PASSWORD '<RAG_READONLY_PASSWORD>';"
```

Expected: `ALTER ROLE`. Without this step, table questions fail.

4. Check the API:

```bash
curl http://127.0.0.1:8000/health
```

Expected: `{"status":"ok"}`.

| Service | Address |
|---|---|
| Web app | http://127.0.0.1:3000 |
| API docs | http://127.0.0.1:8000/docs |
| Flower (background jobs) | http://127.0.0.1:5555 |
| Grafana | http://127.0.0.1:3001 (user `admin`) |
| Prometheus | http://127.0.0.1:9090 |

## Usage

1. Ingest the demo PDF into the demo collection:

```bash
make demo-ingest
```

Expected: the script uploads the file, prints `Indexing queued for document <id>`, and waits until it prints `<filename> is ready`. Pass `PDF="<path>"` to ingest another file.

2. Check a document's status, using the ID printed in step 1:

```bash
make document-status DOCUMENT_ID=<document-uuid>
```

Expected: one row with the file name and `ready`.

3. Ask a question:

```bash
make demo-ask QUERY="What are activation functions used for?"
```

Expected: JSON with `answer`, `route`, and `sources`. Each source names a document, page, and passage.

4. Follow the API and worker logs:

```bash
make logs
```

Expected: one JSON line per request and per indexing step. Stop with Ctrl+C. Background jobs are also visible in Flower at http://127.0.0.1:5555.

In the browser, open http://127.0.0.1:3000, create a collection, add files, and open a chat.

## Evaluation

These runs call paid APIs (Gemini on Vertex and Jina) and take a long time. Run them only when you need the numbers.

1. Run the v4 eval (155 questions in `evals/v4/questions.json`) with one pass and no judge model. Every question goes to `/ask`, and 20 also go to chat:

```bash
make eval-v4-run COLLECTION_ID=<uuid> V4_RUN=<run-name> V4_PASSES=1 V4_ARGS="--no-judge --chat-sample 20"
```

Expected: a report at `evals/v4/report-<run-name>.json` with each answer, its route, passages, and latency.

2. Score retrieval with RAGAS context recall and precision for that report. This step makes no model calls:

```bash
make eval-v4-ragas V4_RUN=<run-name>
```

Expected: `evals/v4/ragas-<run-name>.json` with scores per question and per question kind.

3. Check the table SQL against the golden queries in `evals/v4/finance_gold.json`:

```bash
make eval-sql COLLECTION_ID=<uuid>
```

Expected: a report under `evals/v4/` with the number of questions whose SQL returned the golden rows.

## Development

1. Run lint and tests for the API, and tests, type check, and build for the web app, all in Docker:

```bash
make check
```

Expected: every step passes. Tests use mocks and never call real services.

| Path | Contents |
|---|---|
| `src/app/api/` | FastAPI app (`main.py`), HTTP routes (`routes.py`), and the router dispatch |
| `src/app/rag/` | Ingestion, retrieval, routing, one pipeline per route (`services/`), tables and the SQL guard (`structured/`), prompts |
| `src/app/observability/` | Logs, metrics, and tracing |
| `src/tests/` | API tests (pytest) |
| `apps/web/` | Next.js web app; its tests are in `apps/web/tests/` |
| `evals/v4/` | Eval questions, golden SQL, and reports |

## Architecture

![Architecture](docs/images/architecture.svg)

- **Ingest:** an upload is stored, read, and split into chunks that are embedded into OpenSearch; table files become typed PostgreSQL tables plus one search card per sheet.
- **Ask:** one router call picks document search, SQL over tables, a document summary, a multi-step plan, or a refusal, and the answer uses only what that route found.
- **Evaluate:** the v4 eval sends every question through the API, then RAGAS scores the retrieved passages and the golden-SQL check scores table answers.

## Further reading

- [docs/architecture.md](docs/architecture.md): boundaries, API contracts, and invariants.
- [docs/plan.md](docs/plan.md): milestones and acceptance checks.
- [CHANGELOG.md](CHANGELOG.md): decisions and open items.
