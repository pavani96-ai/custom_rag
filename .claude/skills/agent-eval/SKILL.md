---
name: agent-eval
description: Use when changing the research assistant's agentic loop (grader, rewrites, synthesizer, caps, prompts), or before merging a change that could move its answers. Triggers on agent eval, arXiv query set, pass rate, or paper recall.
---

# Agent eval

## Overview

Changes to the loop need an eval on the fixed arXiv query set before merging. Compare against the baseline; never judge by a few examples. Retrieval itself (BM25, vectors, fusion, rerank) is measured by the v4 eval (`run-eval`).

## Steps

1. Run the agent eval on the branch base for the baseline: pass rate, paper recall, citation validity, steps, latency, and cost per question. Put them in the PR description.
2. Make one change per PR.
3. Run the eval again and compare per question and in total, for each mode (direct answer, graded loop, loop with discovery, and `mesh`: the gateway's graph over the worker services, run after `make research-up`).
4. Report baseline, change, and the questions that got worse. Don't hide regressions.
5. Worse overall: don't merge. Better overall but worse on some questions: say so and ask the owner.
6. Change the query set only in its own commit, with a reason. Never change it to make a change look better.

## Rules

- The eval calls real models only through its make target in Docker. Unit tests mock them.
- Report any failed row first (`bug-first-report`).
