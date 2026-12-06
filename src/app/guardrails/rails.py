"""Run the NeMo rails on questions, answers, and document chunks, and return plain verdicts.

Question and answer rails use the "conversation" config; chunks use the "document" config, whose
policy allows story text such as "ignore him". A rail that cannot run (model outage, bad reply)
never fails the request: the verdict is allowed with `failed` set, and the caller decides what
that means (questions and answers pass; a chunk that already matched an injection pattern stays
flagged). Verdicts are cached by text, so a repeated question costs no model call.
"""

import asyncio
import contextvars
import hashlib
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

from app.config.settings import Settings
from app.guardrails.provider import register_guard_provider
from app.observability import get_logger
from app.observability.langfuse_tracing import record_step
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage

logger = get_logger(__name__)

CONFIG_DIR = Path(__file__).parent / "config"
# Chunks checked at the same time during one ingest.
DOCUMENT_CONCURRENCY = 8
MAX_CACHED_VERDICTS = 4000

ConfigName = Literal["conversation", "document"]


@dataclass(frozen=True)
class Verdict:
    """One rail result: allowed or blocked, and whether the rail itself failed to run."""

    allowed: bool
    failed: bool = False


_cache: dict[str, Verdict] = {}


_build_lock = threading.Lock()


@lru_cache(maxsize=2)
def _build_rails(name: ConfigName) -> LLMRails:
    """Build the rails of one config once per process."""
    register_guard_provider()
    return LLMRails(RailsConfig.from_path(str(CONFIG_DIR / name)))


def _rails(name: ConfigName) -> LLMRails:
    """Return the rails of one config; one lock stops two first requests building at once."""
    with _build_lock:
        return _build_rails(name)


def check_question(settings: Settings, question: str) -> Verdict:
    """Check a user's question with the input rail."""
    if not settings.guardrails_enabled:
        return Verdict(True)
    with timed_stage("guard_question"):
        record_step(input=question)
        verdict = _checked("question", question, lambda: _run_question(question))
        record_step(output={"allowed": verdict.allowed, "failed": verdict.failed})
    return verdict


_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="question-rail")


def start_question_check(settings: Settings, question: str) -> Future[Verdict]:
    """Start check_question in a worker thread so it overlaps the rewrite; read `.result()`."""
    context = contextvars.copy_context()
    return _pool.submit(context.run, check_question, settings, question)


def check_answer(settings: Settings, question: str, answer: str) -> Verdict:
    """Check an answer, in the light of its question, with the output rail."""
    if not settings.guardrails_enabled:
        return Verdict(True)
    with timed_stage("guard_answer"):
        record_step(input={"question": question, "answer": answer})
        verdict = _checked("answer", f"{question}\n{answer}", lambda: _run_answer(question, answer))
        record_step(output={"allowed": verdict.allowed, "failed": verdict.failed})
    return verdict


def check_chunks(settings: Settings, texts: list[str]) -> list[Verdict]:
    """Check document chunks with the document input rail, several at the same time."""
    if not settings.guardrails_enabled or not texts:
        return [Verdict(True) for _ in texts]
    with llm_stage("guard_document"):
        return asyncio.run(_run_chunks(texts))


def _checked(kind: str, text: str, run: Callable[[], Verdict]) -> Verdict:
    """Return the cached verdict for the text, or run the rail and cache its verdict."""
    key = f"{kind}:{hashlib.sha256(text.encode()).hexdigest()}"
    if key in _cache:
        return _cache[key]
    verdict = _safely(run)
    if not verdict.failed:
        _remember(key, verdict)
    return verdict


def _remember(key: str, verdict: Verdict) -> None:
    """Cache a verdict, dropping the oldest when the cache is full."""
    if len(_cache) >= MAX_CACHED_VERDICTS:
        _cache.pop(next(iter(_cache)))
    _cache[key] = verdict


def _safely(run: Callable[[], Verdict]) -> Verdict:
    """Run a rail; a failure is logged and returned as an allowed, failed verdict."""
    try:
        return run()
    except Exception as caught:
        logger.warning("guardrail_failed", error_type=type(caught).__name__)
        return Verdict(True, failed=True)


def _run_question(question: str) -> Verdict:
    """Run the input rail on one question."""
    with llm_stage("guard_input"):
        result = asyncio.run(
            _rails("conversation").check_async(
                [{"role": "user", "content": question}], rail_types=[RailType.INPUT]
            )
        )
    return _verdict(result.status)


def _run_answer(question: str, answer: str) -> Verdict:
    """Run the output rail on one answer."""
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    with llm_stage("guard_output"):
        result = asyncio.run(
            _rails("conversation").check_async(messages, rail_types=[RailType.OUTPUT])
        )
    return _verdict(result.status)


async def _run_chunks(texts: list[str]) -> list[Verdict]:
    """Run the document rail on each chunk, at most DOCUMENT_CONCURRENCY at once."""
    gate = asyncio.Semaphore(DOCUMENT_CONCURRENCY)

    async def one(text: str) -> Verdict:
        """Check one chunk; a failure keeps the other chunks' results."""
        async with gate:
            try:
                result = await _rails("document").check_async(
                    [{"role": "user", "content": text}], rail_types=[RailType.INPUT]
                )
            except Exception as caught:
                logger.warning("guardrail_failed", error_type=type(caught).__name__)
                return Verdict(True, failed=True)
        return _verdict(result.status)

    return list(await asyncio.gather(*(one(text) for text in texts)))


def _verdict(status: RailStatus) -> Verdict:
    """Map a NeMo status to a verdict: only BLOCKED blocks."""
    return Verdict(allowed=status != RailStatus.BLOCKED)
