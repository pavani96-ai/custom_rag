---
name: cache-query
description: Use when adding or changing answer or query caching for the research assistant, Redis cache keys, cache hit or miss behavior, or expiry. Triggers on cache key, fingerprint, normalized query, or Redis.
disable-model-invocation: true
---

# Cache a query

## Overview

Cache keys are exact-match fingerprints of the normalized question, the collection, and the corpus version. No fuzzy or semantic matching without discussing it first. Redis down means serve uncached. Existing cache identities are listed in `docs/architecture.md`; add a new one there.

## Steps

1. Normalize the question in one helper: trim, collapse spaces, lowercase.
2. Build the key with `fingerprint_parts` from `src/app/utils/fingerprint.py` (never `hashlib`) over the normalized text, the collection ID, and the corpus version, with a namespace prefix from settings. The corpus version is a fingerprint of the collection's ready documents, read through the RAG before every lookup (it also keeps the RAG's access check in front of a hit). Built in `src/agents/cache/answer_cache.py`; extend it rather than adding a second cache.
3. Read with a timeout. On a hit, return the cached answer and set `cache.hit=true` on the span.
4. On a miss, run the graph, then store the result with a TTL from settings.
5. If Redis errors or times out, log the error type and answer uncached.
6. Never cache an answer that failed validation, hit a guard rail, was refused, was stopped by a cap, or has `pending_papers` (queued papers will change it once ingested).

## Retention

Every key has a TTL within the retention period in settings (`.claude/rules/data-privacy.md`).

## Test

In `src/tests/`, mock Redis: different spacing or case gives the same key, a hit skips the graph, a miss stores with a TTL, and a Redis failure still answers.
