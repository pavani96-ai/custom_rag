COMPOSE = docker compose --env-file .env -f ops/compose.yaml
export DOCUMENT_ID
PDF ?= docs/demo-docs/8-15 Activation functions.pdf
export PDF
QUERY ?= What is deep learning, and how do neurons in a neural network pass information to each other?
TOP_K ?= 5
COLLECTION_ID ?= 00000000-0000-4000-8000-000000000003
export QUERY TOP_K COLLECTION_ID
export EVAL_UID := $(shell id -u)
export EVAL_GID := $(shell id -g)

.PHONY: env up down prune-old migrate logs document-status demo-ingest demo-search demo-ask ask ingest research-up agent-eval eval-build eval-sql eval-v4-novel eval-v4-run eval-walkthrough eval-v4-ragas eval-v4-compare graph check metrics metrics-targets metrics-raw

# Create .env from the template once, then edit the placeholder values.
env:
	@test -f .env || cp .env.example .env
	@echo "Edit .env and set POSTGRES_PASSWORD."

up: env
	$(COMPOSE) up -d --build
	$(MAKE) prune-old
	$(MAKE) migrate
	$(MAKE) research-up

# Remove images replaced by a rebuild and stopped containers, and trim the build cache to
# BUILD_CACHE_KEEP (owner, 2026-12-09: wiping all of it made every `make check` download torch
# and the other wheels again; the 2026-12-08 rule came from a cache past 5 GB). The cache holds
# the pip download cache of the Dockerfile too. Images in use by running containers are kept.
BUILD_CACHE_KEEP ?= 8GB
# Package index for the image builds (Dockerfile build arg). Use a mirror when PyPI is slow:
# `make check PIP_INDEX_URL=<mirror simple URL>`.
PIP_INDEX_URL ?= https://pypi.org/simple
prune-old:
	docker image prune -f
	docker container prune -f
	docker builder prune -f --reserved-space $(BUILD_CACHE_KEEP)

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
	docker build -f ops/api.Dockerfile --build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) --target eval -t rag-eval:local src
	$(MAKE) prune-old

# Golden-SQL eval on the v4 table questions: the SQL the workflow ran must return the golden
# query's rows. Sends the run to Langfuse when LANGFUSE_* keys are set in .env; always writes
# the local report.
SQL_GOLD ?= v4/finance_gold.json
SQL_REPORT ?= v4/report-sql-$(shell date -u +%Y%m%d-%H%M).json
eval-sql: eval-build
	$(COMPOSE) run --rm --no-deps --entrypoint python eval /app/sql_eval.py \
		"/evals/$(SQL_GOLD)" "/evals/$(SQL_REPORT)" --collection-id "$$COLLECTION_ID" \
		--run-name "$(shell date -u +%F) $(shell git rev-parse --short HEAD)"

# Build the knowledge graph for documents already indexed (about one small-model call per chunk).
# Optional DOCUMENT_IDS="id1 id2" limits it to those documents.
graph:
	@test -n "$$COLLECTION_ID" || (echo "Set COLLECTION_ID"; exit 1)
	$(COMPOSE) exec -T api python - "$$COLLECTION_ID" $$DOCUMENT_IDS < ops/backfill_graph.py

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
	docker build -f ops/api.Dockerfile --build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) --target test -t rag-api-test src; \
		status=$$?; $(MAKE) prune-old; test $$status -eq 0
	docker build --target build -t rag-web-build apps/web; \
		status=$$?; $(MAKE) prune-old; test $$status -eq 0

# Ask the QueryMesh agents one question (src/agents) against the running API: needs `make up`.
# Prints the cited answer as JSON. Example: make ask Q="What is attention?" COLLECTION_ID=<uuid>
export Q
ask:
	@test -n "$$Q" || { echo 'Usage: make ask Q="your question" [COLLECTION_ID=<uuid>]' >&2; exit 2; }
	@$(COMPOSE) build --quiet agents >&2
	@$(COMPOSE) run --rm --no-deps -T agents "$$Q" --collection-id "$$COLLECTION_ID"

# Agent eval (milestone 3): the fixed question set in evals/agent/questions.json, one mode at a
# time (direct, loop, or discovery; discovery adds papers, so run it last). Writes
# evals/agent/report-$(AGENT_RUN)-$(MODE).json; grade it by hand, then summarize with
# `python -m agents.evaluation.eval_report`. Real models: run it in a subagent, not in the main session.
# Example: make agent-eval MODE=loop AGENT_RUN=20261210 COLLECTION_ID=<uuid>
# MODE=mesh needs the worker services running first: make research-up.
AGENT_RUN ?= $(shell date -u +%Y%m%d)
agent-eval:
	@test -n "$$COLLECTION_ID" -a -n "$(MODE)" || { echo 'Usage: make agent-eval MODE=direct|loop|discovery|mesh COLLECTION_ID=<uuid> [AGENT_RUN=name] [AGENT_ARGS="--ids L01,C02"]' >&2; exit 2; }
	@$(COMPOSE) build --quiet agents >&2
	$(COMPOSE) run --rm --no-deps -T -v $(CURDIR)/evals/agent:/evals/agent:ro --entrypoint python agents \
		-m agents.evaluation.eval_cli /evals/agent/questions.json --mode $(MODE) --collection-id "$$COLLECTION_ID" $(AGENT_ARGS) \
		> evals/agent/report-$(AGENT_RUN)-$(MODE).json

# Start the QueryMesh gateway (http://127.0.0.1:8100) and its workers for the web app's Research
# mode. `make up` runs this last (owner, 2026-12-11); run it alone to rebuild just the gateway.
research-up:
	$(COMPOSE) --profile agents up -d --build gateway

# Fetch recent arXiv papers and ingest them into a collection through the running API:
# make ingest COLLECTION_ID=<uuid> [INGEST_ARGS="--category cs.CL --days 7 --limit 5"]
ingest:
	@test -n "$$COLLECTION_ID" || { echo 'Usage: make ingest COLLECTION_ID=<uuid> [INGEST_ARGS="..."]' >&2; exit 2; }
	@$(COMPOSE) build --quiet agents >&2
	@$(COMPOSE) run --rm --no-deps -T --entrypoint python agents -m agents.interfaces.ingest_cli --collection-id "$$COLLECTION_ID" $(INGEST_ARGS)

# Eval v4 (novel + finance + scans). Model calls go to Vertex AI only.
V4_SIZE ?= 90
eval-v4-novel: eval-build
	GEMINI_VERTEX=true $(COMPOSE) run --rm --no-deps --entrypoint python eval /app/v4_build_novel.py \
		/evals/v4/data/red_house_mystery.txt /evals/v4/novel_candidates.json \
		/evals/v4/review.md --size $(V4_SIZE) $(V4_ARGS)

# Full v4 run: chat (TTFT) and /ask for every question, V4_PASSES times, judge on Vertex,
# then token usage joined from the API logs. Compare two reports with eval-v4-compare.
V4_RUN ?= $(shell date -u +%Y%m%d-%H%M)-$(shell git rev-parse --short HEAD)
V4_PASSES ?= 2
# Questions file under evals/v4; set to a subset file to run only some kinds.
V4_QUESTIONS ?= questions.json
# Every question in one chat, in file order, for reading (no scoring): V4_RUN names the file.
eval-walkthrough: eval-build
	@test -n "$$COLLECTION_ID" || (echo "Set COLLECTION_ID"; exit 1)
	GEMINI_VERTEX=true $(COMPOSE) run --rm --no-deps --entrypoint python eval \
		/app/chat_walkthrough.py /evals/v4/$(V4_QUESTIONS) /evals/v4/walkthrough-$(V4_RUN).md \
		--collection-id "$$COLLECTION_ID" $(V4_ARGS)

eval-v4-run: eval-build
	@test -n "$$COLLECTION_ID" || (echo "Set COLLECTION_ID"; exit 1)
	@date -u +%Y-%m-%dT%H:%M:%SZ > evals/v4/.run-start
	GEMINI_VERTEX=true $(COMPOSE) run --rm --no-deps -e EVAL_GIT_SHA=$(shell git rev-parse --short HEAD) \
		--entrypoint python eval /app/v4_eval.py /evals/v4/$(V4_QUESTIONS) \
		/evals/v4/report-$(V4_RUN).json --collection-id "$$COLLECTION_ID" \
		--run-name $(V4_RUN) --passes $(V4_PASSES) $(V4_ARGS)
	$(COMPOSE) logs api --no-log-prefix --since $$(cat evals/v4/.run-start) \
		> evals/v4/api-logs-$(V4_RUN).jsonl
	$(COMPOSE) run --rm --no-deps --entrypoint python eval /app/v4_report.py usage \
		/evals/v4/report-$(V4_RUN).json /evals/v4/api-logs-$(V4_RUN).jsonl $(V4_PRICES)

# RAGAS retrieval scores (context recall and precision, no model calls) for a saved report:
# make eval-v4-ragas V4_RUN=<name>
eval-v4-ragas: eval-build
	$(COMPOSE) run --rm --no-deps --entrypoint python eval /app/ragas_scores.py \
		/evals/v4/$(V4_QUESTIONS) /evals/v4/report-$(V4_RUN).json /evals/v4/ragas-$(V4_RUN).json

eval-v4-compare: eval-build
	$(COMPOSE) run --rm --no-deps --entrypoint python eval /app/v4_report.py compare \
		/evals/v4/$(BASE) /evals/v4/$(NEW)
