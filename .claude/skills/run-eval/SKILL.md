---
name: run-eval
description: Run the v4 eval (155 questions in evals/v4/questions.json) against the running API, then the RAGAS context scores. Costs Vertex and Jina calls for the answers; no judge calls.
disable-model-invocation: true
model: haiku
effort: low
---

1. Confirm `make up` is running and the API answers on 127.0.0.1:8000.
2. Confirm `COLLECTION_ID` is the v4 collection (`evals/v4/collection_id.txt`). Ask the user if it is not.
3. Run `make eval-v4-run V4_RUN=<name> V4_PASSES=1 V4_ARGS="--no-judge --chat-sample 20"`: every question on `/ask`, about 20 on chat.
4. Run `make eval-v4-ragas V4_RUN=<name>`: RAGAS context recall and precision, no model calls.
5. Report errors and failed rows first, then the scores per question kind. A subagent grades the answers by hand (no LLM judge). Do not edit files.
