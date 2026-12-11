---
name: postgres-query
description: Use when writing SQL for the research assistant (papers registry, agent memory, migrations, reads and writes from agents), or when code builds a query string from input. Triggers on SELECT, INSERT, migration, or psycopg.
disable-model-invocation: true
---

# Postgres query

## Overview

All SQL goes through `Db` in `src/app/db/database.py` (`db.query`, `db.query_one`, `db.query_value`, `db.execute`, `db.transaction()`). Never open a cursor or call `psycopg.connect` elsewhere. Every value is a bound parameter. See `.claude/rules/security.md` and the SQL rules in `CLAUDE.md`.

## Steps

1. Write the SQL with placeholders for every value. Never use `%`, `+`, `.format`, or f-strings to put input into SQL. Identifiers come from a fixed allow-list in code, never from input.
2. Put the queries for a feature in their own module under `src/app/db/`, next to the existing ones.
3. A schema change is a new numbered file in `src/app/db/migrations/`, run by the migration runner. Destructive migrations need the owner's approval first.
4. Store only what the feature needs. Rows with user text follow the retention period in settings, with a cleanup query for expired rows.
5. Test in `src/tests/` with a mocked `Db`: check the SQL shape and the parameters.

## Rules

- Ask before any destructive or production-changing command (drop, truncate, delete without a where clause, anything in cloud).
- Never grant `rag_readonly` new rights for agent tables.
