---
name: eval-compare
description: Report a finished v4 and golden-SQL eval run against the baseline (quality per kind, latency, cost, false blocks). Reads reports only; makes no model calls.
disable-model-invocation: true
model: haiku
effort: low
---

1. Find the newest `evals/v4/report-*.json` (not `.partial.jsonl`, not `.rescored.json`) and the baseline `evals/v4/report-20261206-0143-bef1251.rescored.json`.
2. Run `make eval-v4-compare` for the two reports. Do not start any eval.
3. Report in this order, one short line each:
   - Overall pass rate vs baseline 103/148, then per kind (novel_multihop baseline 7/28, summary 2/7, injection 13/15).
   - Golden SQL vs baseline 20/29 (`sql.log` in the scratchpad).
   - Latency p50 and p95 vs baseline 10.5 s and about 42 s.
   - Cost and cached tokens vs baseline $2.68.
   - False guard blocks (normal questions refused) and any rows with an `error` field.
4. If any row has an error, list the first error text and stop: those rows are not valid results.
5. Do not edit files.
