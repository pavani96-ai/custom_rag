---
name: ingest-arxiv
description: Use when building or changing arXiv ingestion (arXiv API fetch, the discovery or ingestion agent, the papers registry, the Celery beat schedule) or the make ingest command.
disable-model-invocation: true
---

# Ingest arXiv

## Overview

The research assistant fetches papers from the arXiv API and hands the PDFs to the RAG over its HTTP API (`POST /collections/{id}/uploads`, then `/documents/ingest`, then `GET /collections/{id}/jobs/{job_id}`), through the agents' RAG client. It never imports the ingestion code and adds no parsing, chunking, or embedding of its own. Re-running ingestion never creates duplicates. A Celery beat schedule runs the daily fetch.

## Steps

1. Fetch metadata through the arXiv client: at most one request every 3 seconds (API and PDFs), a timeout, and backoff. Sort by last update so new versions are found. Parse the Atom feed with defusedxml.
2. Check the `papers` registry (a migration in `src/app/db/migrations/`, queries through `Db`) for `(arxiv_id, version)`. Skip a version already indexed.
3. Download the PDF by versioned ID from the base URL in settings (never a link from the feed), streamed with a size cap, and check it is a PDF.
4. Upload it and queue indexing through the RAG client. Upload IDs are the SHA256 of the bytes and the RAG answers repeated bytes with `duplicate`, so both calls are safe to retry. Record the document and job IDs in the registry.
5. Poll the job with backoff until `succeeded` or `failed`; record the error on failure. A newer version is uploaded as a new document; once it is ready, the old one is deleted through the API's document delete route (`DELETE /collections/{id}/documents/{document_id}`; `reingest` only re-indexes the stored original). Bump the corpus version after a success (cache invalidation).
6. Log counts and timings: papers seen, skipped, ingested, failed. Never log paper text or questions.
7. Test in `src/tests/` with arXiv and the RAG API mocked (httpx `MockTransport`): a re-run gives no duplicates, a new version replaces the old, and a failed job is recorded with its error.

## Rules

- Parsing, chunking, and embedding changes go in `src/app/rag/ingestion/`, never in the agents.
- The papers registry belongs to the agents: it is their own table, never a join against the RAG's document tables.
- `make ingest` and the beat task both call the ingestion agent's one `ingest_paper`. No second code path.
