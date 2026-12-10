# Runtime image for the API and the Celery worker. Compose sets the command per service.
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10
WORKDIR /app
# Package index for the installs below (build arg). PyPI is the default; pass
# `make check PIP_INDEX_URL=<mirror>` when PyPI is slow.
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements.txt requirements-guardrails.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt
# NeMo Guardrails without its fastembed dependency: the self-check rails do not use it.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -r requirements-guardrails.txt
COPY app ./app
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Test image: lint and unit tests. `make check` builds this target, so failures stop the check.
FROM runtime AS test
USER root
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements-dev.txt requirements-mcp.txt requirements-agents.txt pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-dev.txt
# QueryMesh agents (src/agents): call the API over HTTP only, tested here with the API code.
COPY agents ./agents
COPY tests ./tests
RUN ruff check app agents tests && pytest -q -p no:cacheprovider

# QueryMesh agents image: `make ask` runs the agent CLI here. The agents reach the API over HTTP
# only; they share the API's settings and logging code, so they build on the runtime image.
FROM runtime AS agents
USER root
ARG PIP_INDEX_URL=https://pypi.org/simple
# The workers' MCP and A2A libraries (kept out of the runtime image, which the API shares).
COPY requirements-agents.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-agents.txt
COPY agents ./agents
USER app
ENTRYPOINT ["python", "-m", "agents.interfaces.cli"]

# MCP server: the RAG tools over streamable HTTP for other agents (QueryMesh). It only calls the
# API, so the image holds the MCP SDK and its HTTP client, no model or database stack.
FROM python:3.12-slim AS mcp
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
ARG PIP_INDEX_URL=https://pypi.org/simple
WORKDIR /app
COPY requirements-mcp.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-mcp.txt
COPY app ./app
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8765
CMD ["python", "-m", "app.mcp.server"]

# Offline evaluation tooling is kept out of the API and worker image.
FROM runtime AS eval
USER root
ARG PIP_INDEX_URL=https://pypi.org/simple
# rapidfuzz: partial text match for the RAGAS context scores (ops/ragas_scores.py).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install ragas==0.4.4 rapidfuzz==3.14.7
USER app
