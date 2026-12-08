# Runtime image for the API and the Celery worker. Compose sets the command per service.
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
# CPU-only PyTorch for Docling's layout models. Installing it first from the CPU index keeps
# the CUDA wheels out of the image; the requirements install then finds torch already present.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1+cpu torchvision==0.29.1+cpu
COPY requirements.txt requirements-guardrails.txt ./
RUN pip install -r requirements.txt
# NeMo Guardrails without its fastembed dependency, which conflicts with Docling's Hugging Face stack.
RUN pip install --no-deps -r requirements-guardrails.txt
COPY app ./app
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app/.cache
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Test image: lint and unit tests. `make check` builds this target, so failures stop the check.
FROM runtime AS test
USER root
COPY requirements-dev.txt requirements-mcp.txt pyproject.toml ./
RUN pip install -r requirements-dev.txt
COPY tests ./tests
RUN ruff check app tests && pytest -q -p no:cacheprovider

# MCP server: the RAG tools over streamable HTTP for other agents (QueryMesh). It only calls the
# API, so the image holds the MCP SDK and its HTTP client, no model or database stack.
FROM python:3.12-slim AS mcp
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements-mcp.txt ./
RUN pip install -r requirements-mcp.txt
COPY app ./app
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8765
CMD ["python", "-m", "app.mcp.server"]

# Offline evaluation tooling is kept out of the API and worker image.
FROM runtime AS eval
USER root
# rapidfuzz: partial text match for the RAGAS context scores (ops/ragas_scores.py).
RUN pip install ragas==0.4.4 rapidfuzz==3.14.7
USER app
