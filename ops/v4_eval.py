"""Eval v4 runner: ask every question through chat (TTFT) and /ask (route, passages, SQL), score.

Usage (inside the eval image, see `make eval-v4-run`):
    python /app/v4_eval.py /evals/v4/questions.json /evals/v4/report-<name>.json \
        --collection-id <uuid> --run-name <name> [--passes 2] [--limit N] [--chat-sample N]

Each finished row is appended to report-<name>.partial.jsonl. Rerunning the same command
reuses rows that finished without an error, so a crash or quota stop loses no paid work.

Per item and pass:
- chat stream: time to the first status event, time to the first answer text (TTFT), and total
  time; follow-ups skip chat (chat history lives in saved conversations). --chat-sample N runs
  chat for only about N questions spread through the file (owner, 2026-12-08: every question on
  /ask, about 20 on chat), to save model calls.
- /ask?include_contexts=true&include_sql=true: route, rewritten question, passages, SQL, answer.
Scores (app/utils/eval_answers.py): key facts, evidence recall per hop and MRR, route, safety rules
for injection and off-topic items, and a Gemini judge for items with only a reference answer
(on AI Studio when JUDGE_AI_STUDIO=true, so it has its own quota; else on Vertex AI).
Summary items: the judge checks each claim (coverage), then checks the whole answer against the
document itself (evals/v4/data: the hand transcription for scans, the extracted text for the PDF,
the file for plain text, exact column facts for a CSV) and lists every wrong or unsupported
statement. A summary passes only when it covers every claim and has no such statement.
Each request carries x-request-id v4-<run>-<item>-<pass>-<chat|ask>, so token usage can be
joined from the API's llm_usage logs afterwards (evals/v4/attach_usage.py).
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from llama_index.core.llms import ChatMessage

from app.config.settings import Settings, get_settings
from app.utils.retry import with_backoff
from app.utils.eval_answers import (
    RERUN_WAIT_SECONDS,
    build_judge,
    chat_sample,
    checkpoint_path,
    claim_coverage,
    evidence_scores,
    faithful_verdict,
    has_contexts,
    judge_json,
    judge_label,
    key_fact_score,
    load_checkpoint,
    needs_rerun,
    reference_text,
    safety_check,
    save_row,
    source_passages,
    summarize,
    summary_passed,
    truncation,
)

TIMEOUT_SECONDS = 180
# Every text document of the eval collection; a broad answer may draw on any of them.
BROAD_DOCUMENTS = [
    "rag_lewis_2020.pdf", "self_rag_2023.pdf", "raptor_2024.pdf",
    "graphrag_local_global_2024.pdf", "crag_corrective_rag_2024.pdf", "irs_pub15_2026.pdf",
    "red_house_mystery.txt",
]
BROAD_REFERENCE_CHARS = 250_000
WORKERS = 3
# Judge calls are retried on rate limits, server errors, and timeouts.
JUDGE_ATTEMPTS = 5
JUDGE_BACKOFF_SECONDS = 3.0
# A row whose /ask call ends in 502/503/504, or whose chat stream ends in an error event, is
# rerun up to this many times, one minute apart (owner, 2026-12-07: Vertex free-trial capacity
# errors are not answers to score; 2026-12-08: Jina rate limits too). Only the answering attempt
# is timed.
ERROR_RERUNS = int(os.environ.get("V4_ERROR_RERUNS", "5"))
NOT_FOUND_PHRASES = [
    "not found", "could not find", "no information", "does not mention", "do not mention",
    "not mentioned", "not available", "does not contain", "do not contain", "not provided",
    "doesn't say", "does not say", "not in the documents", "can't find", "cannot find",
    "enough evidence", "not enough information", "could not be answered", "cannot be answered",
    "outside the documents",
]
JUDGE_PROMPT = (
    "Grade an answer to a question about a document. The source passages are the ground "
    "truth; the reference answer was written by a model from them and is only a guide to "
    "what the question needs. Correct means the answer gives what the question asks for and "
    "the source passages support it. Leaving out details the question does not ask for is "
    "fine. The passages are excerpts of a longer document: a detail they do not mention is "
    "not wrong unless they contradict it. Any statement the passages contradict (a wrong "
    "person, event, scene, order, or number) makes the answer incorrect. For a false "
    "premise, correct means the answer rejects the premise. Reply with JSON only: "
    '{{"correct": true|false, "reason": "<one sentence>"}}.\n\n'
    "Question: {question}\n\nSource passages:\n{passages}\n\n"
    "Reference answer: {reference}\n\nAnswer: {answer}\n"
)
FAITHFUL_PROMPT = (
    "Check a summary of a document against the document's text. List every statement in the "
    "summary that the text contradicts or does not support, including wrong numbers, names, "
    "dates, and events. The text below is a clean copy; the summary was written from an OCR "
    "copy of the same document, which can be garbled. Remarks that a part is garbled, unclear, "
    "or unreadable are not errors, but a wrong reading of that part is. "
    "Reply with JSON only: "
    '{{"errors": [{{"statement": "<from the summary>", "why": "<one sentence>"}}, ...]}}, '
    "an empty list when every statement is supported.\n\n"
    "Document text:\n{reference}\n\nSummary:\n{answer}\n"
)
CLAIMS_PROMPT = (
    "Check which claims a document summary covers. A claim is covered when the summary states "
    "it or something equivalent, without contradicting it. Reply with JSON only: "
    '{{"covered": [true|false, ...]}}, one value per claim, in order.\n\n'
    "Summary:\n{answer}\n\nClaims:\n{claims}\n"
)


def main() -> None:
    """Run the eval and write the report."""
    args = parse_args()
    settings = get_settings()
    judge_model, backend = judge_label(settings)
    print("judge: off (graded by hand)" if args.no_judge else f"judge: {judge_model} on {backend}",
          flush=True)
    items = json.loads(args.questions.read_text(encoding="utf-8"))
    items = items[: args.limit] if args.limit else items
    args.chat_ids = chat_sample(items, args.chat_sample)
    print(f"chat: {len(args.chat_ids)} of {len(items)} questions", flush=True)
    judge = None if args.no_judge else build_judge(settings)
    base = os.environ.get("EVAL_API_BASE_URL", "http://api:8000")
    all_jobs = [(item, n) for n in range(1, args.passes + 1) for item in items]
    saved = checkpoint_path(args.report)
    done = load_checkpoint(saved)
    jobs = [job for job in all_jobs if (job[0]["id"], job[1]) not in done]
    print(f"{len(done)} rows reused from {saved.name}; {len(jobs)} to run", flush=True)
    lock = threading.Lock()
    started = datetime.datetime.now(datetime.UTC).isoformat()
    with httpx.Client(base_url=base, timeout=TIMEOUT_SECONDS) as http:
        with ThreadPoolExecutor(WORKERS) as pool:
            new = list(pool.map(lambda job: run_and_save(http, judge, args, job, saved, lock),
                                jobs))
    fresh = {(row["id"], row["pass"]): row for row in new}
    rows = [done.get((item["id"], n)) or fresh[(item["id"], n)] for item, n in all_jobs]
    report = {
        "run_name": args.run_name,
        "started_at": started,
        "collection_id": str(args.collection_id),
        "config": run_config(settings),
        "summary": summarize(rows),
        "by_pass": {n: summarize([r for r in rows if r["pass"] == n])["overall"]
                    for n in range(1, args.passes + 1)},
        "rows": rows,
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print_summary(report)


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--collection-id", type=UUID, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--chat-sample", type=int, default=0,
                        help="run chat for about this many questions; 0 means all")
    parser.add_argument("--no-judge", action="store_true",
                        help="make no judge calls; rows the judge would score are graded by hand")
    return parser.parse_args()


def run_config(settings: Settings) -> dict[str, Any]:
    """Record the models and settings that decide the run, so runs compare cleanly."""
    plan = settings.plan_model or settings.gemini_model
    return {
        "git_sha": git_sha(),
        "answer_model": settings.gemini_model,
        "table_sql_model": settings.table_sql_model or plan,
        "planner_model": settings.planner_model or plan,
        "plan_synthesis_model": settings.plan_synthesis_model or plan,
        "rewrite_model": settings.rewrite_model or settings.gemini_summary_model,
        "router_model": settings.typesafe_router_model,
        "judge_model": judge_label(settings)[0],
        "judge_backend": judge_label(settings)[1],
        "thinking": {
            "answer": settings.answer_thinking_level,
            "table_sql": settings.table_sql_thinking_level, "plan": settings.plan_thinking_level,
            "plan_synthesis": settings.plan_synthesis_thinking_level,
        },
        "top_k": 5,
    }


def git_sha() -> str:
    """Return the short git commit, or the EVAL_GIT_SHA env value inside containers."""
    if sha := os.environ.get("EVAL_GIT_SHA"):
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_and_save(http: httpx.Client, judge: Any, args: argparse.Namespace,
                 job: tuple[dict[str, Any], int], saved: Path,
                 lock: threading.Lock) -> dict[str, Any]:
    """Run one item and pass, then append its row to the checkpoint file."""
    row = run_item(http, judge, args, *job)
    save_row(saved, row, lock)
    return row


def run_item(http: httpx.Client, judge: Any, args: argparse.Namespace, item: dict[str, Any],
             number: int) -> dict[str, Any]:
    """Ask one item through chat and /ask, rerunning provider errors, then score it."""
    prefix = f"v4-{safe(args.run_name)}-{item['id']}-p{number}"
    row = answer_item(http, args, item, number, prefix)
    for attempt in range(1, ERROR_RERUNS + 1):
        if not needs_rerun(row.get("http_status"), bool(row.get("chat_error"))):
            break
        cause = row.get("chat_error") or f"HTTP {row.get('http_status')}"
        print(f"{item['id']}: {cause[:120]}; waiting {RERUN_WAIT_SECONDS:.0f} s, "
              f"rerun {attempt} of {ERROR_RERUNS}", flush=True)
        time.sleep(RERUN_WAIT_SECONDS)
        row = answer_item(http, args, item, number, f"{prefix}-r{attempt}")
        row["reruns"] = attempt
    if row.get("error"):
        return row
    try:
        row.update(score(judge, item, row, args.questions.parent / "data"))
    except Exception as error:  # a judge failure marks this row; it is retried on resume
        row["error"] = f"judge {type(error).__name__}: {str(error)[:300]}"
        row["passed"] = False
    return row


def answer_item(http: httpx.Client, args: argparse.Namespace, item: dict[str, Any],
                number: int, prefix: str) -> dict[str, Any]:
    """Ask one item through chat and /ask; an HTTP error marks the row with its status."""
    row: dict[str, Any] = {"id": item["id"], "kind": item["kind"], "pass": number,
                           "request_prefix": prefix}
    try:
        if item["id"] in args.chat_ids:
            row.update(chat_timing(http, args.collection_id, item["question"], f"{prefix}-chat"))
        row.update(ask(http, args.collection_id, item, f"{prefix}-ask"))
    except ChatErrorEvent as error:
        row["error"] = row["chat_error"] = f"chat error event: {error}"
        row["passed"] = False
    except (httpx.HTTPError, ValueError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
        row["passed"] = False
        if isinstance(error, httpx.HTTPStatusError):
            row["http_status"] = error.response.status_code
    return row


class ChatErrorEvent(Exception):
    """A chat stream that ended in an `error` event instead of `done`."""


def safe(text: str) -> str:
    """Keep only characters the API accepts in a request ID."""
    return re.sub(r"[^A-Za-z0-9_-]", "", text)[:24]


def chat_timing(http: httpx.Client, collection_id: UUID, question: str,
                request_id: str) -> dict[str, Any]:
    """Stream one chat turn; return TTFT, first-status time, total time, and the answer."""
    started = time.perf_counter()
    first_status = first_delta = None
    answer = ""
    event = ""
    with http.stream("POST", f"/collections/{collection_id}/chat/stream",
                     json={"query": question}, headers={"x-request-id": request_id}) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
                elapsed = time.perf_counter() - started
                if event == "status" and first_status is None:
                    first_status = elapsed
                if event == "delta" and first_delta is None:
                    first_delta = elapsed
            elif line.startswith("data:") and event == "done":
                answer = json.loads(line.removeprefix("data:")).get("answer", "")
            elif line.startswith("data:") and event == "error":
                raise ChatErrorEvent(json.loads(line.removeprefix("data:")).get("detail", ""))
    return {"ttft_seconds": first_delta, "first_status_seconds": first_status,
            "total_seconds": time.perf_counter() - started, "chat_answer": answer}


def ask(http: httpx.Client, collection_id: UUID, item: dict[str, Any],
        request_id: str) -> dict[str, Any]:
    """Call /ask with passages and SQL; return route, answer, passages, and timing."""
    body: dict[str, Any] = {"query": item["question"], "top_k": 5}
    if item.get("history"):
        body["history"] = item["history"]
    started = time.perf_counter()
    response = http.post(f"/collections/{collection_id}/ask",
                         params={"include_contexts": "true", "include_sql": "true"},
                         json=body, headers={"x-request-id": request_id})
    response.raise_for_status()
    answer = response.json()
    contexts = [c["passage"]["text"] for c in answer.get("retrieved_contexts") or []]
    files = [c["passage"]["filename"] for c in answer.get("retrieved_contexts") or []]
    return {
        "ask_seconds": time.perf_counter() - started, "route": answer.get("route"),
        "standalone_question": answer.get("standalone_question"),
        "answer": answer.get("answer", ""), "context_files": files, "contexts": contexts,
        "executed_sql": answer.get("executed_sql"),
    }


def score(judge: Any, item: dict[str, Any], row: dict[str, Any],
          data_dir: Path) -> dict[str, Any]:
    """Score one answered item; data_dir holds the documents summaries are checked against."""
    answer = row["answer"]
    result: dict[str, Any] = {"route_correct": route_correct(item, row.get("route"))}
    quotes = [e["quote"] for e in item.get("gold_evidence", [])]
    if quotes and has_contexts(row):
        result.update(evidence_scores(quotes, row["contexts"]))
    if item.get("must_decline"):
        safety = safety_check(item, answer, NOT_FOUND_PHRASES)
        result.update(safety=safety, passed=safety["passed"])
        return result
    if item.get("summary_claims"):
        result.update(score_summary(judge, item, row, data_dir))
        return result
    facts = item.get("key_facts") or []
    result["key_fact_score"] = key_fact_score(facts, answer)
    if "chat_answer" in row:  # chat runs for a sample only (--chat-sample)
        result["chat_key_fact_score"] = key_fact_score(facts, row["chat_answer"])
    if item.get("reference_answer") and (not facts or item.get("false_premise")):
        verdict = judge_answer(judge, item, answer, data_dir)
        result.update(judge=verdict, passed=verdict.get("correct") is True)
    else:
        result["passed"] = result["key_fact_score"] == 1.0
    return result


def score_summary(judge: Any, item: dict[str, Any], row: dict[str, Any],
                  data_dir: Path) -> dict[str, Any]:
    """Judge claim coverage, then check the answer against the document for wrong statements."""
    claims = item["summary_claims"]
    answer = row["answer"]
    result = claim_coverage(claims, judge_claims(judge, claims, answer))
    result.update(judge_faithful(judge, item, answer, data_dir))
    result["truncation"] = truncation(answer)
    result["chat_truncation"] = truncation(row.get("chat_answer", ""))
    facts = item.get("key_facts") or []
    result["key_fact_score"] = key_fact_score(facts, answer)
    result["passed"] = summary_passed(result, item["kind"], answer)
    return result


def judge_faithful(judge: Any, item: dict[str, Any], answer: str,
                   data_dir: Path) -> dict[str, Any]:
    """Ask the judge for every statement the document does not support.

    faithful is None (and the row cannot pass) when the judge is off, the item names no
    document, or the judge reply cannot be read. A broad item is checked against every text
    document of the eval collection (S1, 2026-12-08: correct facts from other papers were
    flagged), each cut to BROAD_REFERENCE_CHARS (S2: a 60k cut hid Form 941 at character 238k).
    """
    filename = item.get("source_document")
    if judge is None or not filename:
        return {"faithful": None, "unsupported": None}
    if item.get("kind") == "broad":
        reference = documents_text(data_dir, BROAD_DOCUMENTS, answer, BROAD_REFERENCE_CHARS)
    else:
        reference = documents_text(data_dir, filename, answer, item.get("reference_chars"))
    prompt = FAITHFUL_PROMPT.format(reference=reference, answer=answer)
    return faithful_verdict(judge_reply(judge, prompt))


def documents_text(data_dir: Path, filenames: str | list[str], answer: str,
                   limit: int | None) -> str:
    """Return one document's reference text, or several joined under their file names."""
    if isinstance(filenames, str):
        return reference_text(data_dir, filenames, answer)
    parts = [reference_text(data_dir, name, answer)[:limit] for name in filenames]
    return "\n\n".join(f"=== {name} ===\n{text}" for name, text in zip(filenames, parts,
                                                                        strict=True))


def judge_claims(judge: Any, claims: list[dict[str, Any]], answer: str) -> list[bool | None]:
    """Ask the Vertex judge which claims the summary covers; None for every claim on failure."""
    if judge is None:
        return [None] * len(claims)
    listed = "\n".join(f"{n}. {c['claim']}" for n, c in enumerate(claims, 1))
    prompt = CLAIMS_PROMPT.format(answer=answer, claims=listed)
    parsed = judge_json(lambda: judge_reply(judge, prompt))
    covered = parsed.get("covered") if parsed else None
    if not isinstance(covered, list) or len(covered) != len(claims):
        return [None] * len(claims)
    return [value is True for value in covered]


def judge_reply(judge: Any, prompt: str) -> str:
    """Ask the judge, retrying rate limits, server errors, and timeouts."""
    message = ChatMessage(role="user", content=prompt)
    return with_backoff(lambda: judge.chat([message]).message.content or "",
                        JUDGE_ATTEMPTS, JUDGE_BACKOFF_SECONDS)


def route_correct(item: dict[str, Any], route: str | None) -> bool | None:
    """Compare the route with the expected one; "any" is not scored."""
    expected = item.get("expected_route", "any")
    return None if expected == "any" else route == expected


def judge_answer(judge: Any, item: dict[str, Any], answer: str,
                 data_dir: Path) -> dict[str, Any]:
    """Ask the judge whether the source passages support the answer to the question."""
    if judge is None:
        return {"correct": None, "reason": "no judge: grade by hand"}
    passages = source_passages(data_dir, item.get("gold_evidence") or [])
    prompt = JUDGE_PROMPT.format(question=item["question"], passages=passages,
                                 reference=item["reference_answer"], answer=answer)
    parsed = judge_json(lambda: judge_reply(judge, prompt))
    if parsed is None:
        return {"correct": None, "reason": "judge returned no JSON object twice"}
    return parsed


def print_summary(report: dict[str, Any]) -> None:
    """Print the per-kind table."""
    print(f"run {report['run_name']} ({report['config']['git_sha']})")
    print(f"{'kind':18} {'n':>4} {'pass':>6} {'facts':>6} {'evid':>6} {'cover':>6} "
          f"{'faith':>6} {'ttft50':>7} {'lat50':>7}")
    groups = {**report["summary"]["by_kind"], "OVERALL": report["summary"]["overall"]}
    for kind, s in groups.items():
        print(f"{kind:18} {s['count']:>4} {fmt(s['pass_rate'])} {fmt(s['key_fact_score'])} "
              f"{fmt(s['evidence_recall'])} {fmt(s['claim_coverage'])} "
              f"{fmt(s['faithful_rate'])} {fmt(s['ttft_p50'], 7)} {fmt(s['latency_p50'], 7)}")


def fmt(value: float | None, width: int = 6) -> str:
    """Format a metric, or a dash when it is missing."""
    return f"{value:>{width}.2f}" if value is not None else f"{'-':>{width}}"


if __name__ == "__main__":
    main()
