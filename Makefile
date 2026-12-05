COMPOSE = docker compose --env-file .env -f ops/compose.yaml
export DOCUMENT_ID
PDF ?= docs/demo-docs/Transformer_Theory_Notes.pdf
export PDF
QUERY ?= What is deep learning, and how do neurons in a neural network pass information to each other?
TOP_K ?= 5
COLLECTION_ID ?= 00000000-0000-4000-8000-000000000003
export QUERY TOP_K COLLECTION_ID
export EVAL_UID := $(shell id -u)
export EVAL_GID := $(shell id -g)
EVAL_LIMIT ?= 0
EVAL_QUESTIONS_PER_PAGE ?= 2
EVAL_DATASET ?= eval-dataset.json
EVAL_REPORT ?= eval-report.json
export EVAL_DATASET EVAL_REPORT

.PHONY: env up down prune-old migrate logs document-status demo-ingest demo-search demo-ask eval-build eval-dataset eval-run eval-sql check metrics metrics-targets metrics-raw

# Create .env from the template once, then edit the placeholder values.
env:
	@test -f .env || cp .env.example .env
	@echo "Edit .env and set POSTGRES_PASSWORD."

up: env
	$(COMPOSE) up -d --build
	$(MAKE) prune-old
	$(MAKE) migrate

# Remove images replaced by a rebuild, stopped containers, and build cache older than 7 days.
# Images in use by running containers are kept. Build cache from the last 7 days stays for speed.
prune-old:
	docker image prune -f
	docker container prune -f
	docker builder prune -f --filter until=168h

# Apply pending SQL migrations inside the API container. Safe to run repeatedly.
migrate:
	$(COMPOSE) exec -T api python -m app.db.migrate

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f api worker

document-status:
	@test -n "$$DOCUMENT_ID" || { echo "Usage: make document-status DOCUMENT_ID=<document UUID>" >&2; exit 2; }
	@echo "SELECT filename, status FROM documents WHERE id = :'document_id'::uuid;" | \
		$(COMPOSE) exec -T postgres psql -X -U rag -d rag \
		-v ON_ERROR_STOP=1 -v document_id="$$DOCUMENT_ID"

demo-ingest:
	@python3 ops/demo_ingest.py "$$PDF" $(COMPOSE)

demo-search demo-ask:
	@payload=$$(python3 -c 'import json, os; print(json.dumps({"query": os.environ["QUERY"], "top_k": int(os.environ["TOP_K"])}))') && \
		curl --silent --show-error --fail-with-body --write-out '\n' \
		--header 'Content-Type: application/json' --data "$$payload" \
		"http://localhost:8000/collections/$$COLLECTION_ID/$(patsubst demo-%,%,$@)"

eval-build:
	docker build -f ops/api.Dockerfile --target eval -t rag-eval:local src

eval-dataset: eval-build
	@mkdir -p evals
	$(COMPOSE) run --rm --no-deps eval generate "/inputs" \
		"/evals/$$EVAL_DATASET" --questions-per-page $(EVAL_QUESTIONS_PER_PAGE)

eval-run: eval-build
	$(COMPOSE) run --rm --no-deps eval score "/evals/$$EVAL_DATASET" \
		"/evals/$$EVAL_REPORT" --collection-id "$$COLLECTION_ID" \
		--top-k "$$TOP_K" --limit $(EVAL_LIMIT)

# Golden-SQL eval: the SQL the workflow ran must return the golden query's result. Sends the
# run to Langfuse when LANGFUSE_* keys are set in .env; always writes the local report.
SQL_GOLD ?= v3/sql_gold.json
eval-sql: eval-build
	$(COMPOSE) run --rm --no-deps --entrypoint python eval /app/sql_eval.py \
		"/evals/$(SQL_GOLD)" "/evals/$$EVAL_REPORT" --collection-id "$$COLLECTION_ID" \
		--run-name "$(shell date -u +%F) $(shell git rev-parse --short HEAD)"

# Print where to look at metrics. Prometheus and Grafana run in `make up`.
metrics:
	@echo "Prometheus: http://127.0.0.1:9090   (targets: http://127.0.0.1:9090/targets)"
	@echo "Grafana:    http://127.0.0.1:3001   (folder RAG, dashboard RAG overview)"
	@echo "Raw API metrics: make metrics-raw SERVICE=api   (or SERVICE=worker)"

# Show each Prometheus scrape target and whether it is up.
metrics-targets:
	@curl --silent --show-error --fail http://127.0.0.1:9090/api/v1/targets | \
		python3 -c 'import json,sys; [print(t["labels"]["job"], t["scrapeUrl"], t["health"]) \
		for t in json.load(sys.stdin)["data"]["activeTargets"]]'

# Print the raw Prometheus text from inside a container. SERVICE is api or worker.
SERVICE ?= api
metrics-raw:
	$(COMPOSE) exec -T $(SERVICE) python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:9464/metrics', timeout=5).read().decode())"

# Runs lint and tests for the API and the web type check and build, all in Docker.
check:
	docker build -f ops/api.Dockerfile --target test -t rag-api-test src
	docker build --target build -t rag-web-build apps/web
