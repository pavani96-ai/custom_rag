---
name: run-make-check
description: Use when work is about to be called done, a PR is being prepared, or lint, type, or test failures appear. Runs make check in Docker and fixes what fails.
---

# Run make check

## Overview

Every tool runs in Docker through `make`. Never run ruff, pytest, or the web build on the host. Work is done only when `make check` passes (API lint and tests, web typecheck and build).

## Steps

1. Run `make check` from the repo root and keep the full output.
2. On a failure, read the first error and fix its cause. Don't weaken tests or add `# type: ignore` / `noqa` without a reason on the same line.
3. Re-run until it passes. Show the passing output before saying the work is done.

## Rules

- Never claim success from a partial run (for example, pytest alone).
- Don't run `ruff format` (`.claude/rules/code style.md`).
- Tests mock Redis, Neo4j, Postgres, Jina, Vertex AI, and arXiv.
- A failure outside your change: say so and name the file. Don't fix unrelated code silently.
