"""Run the answer rail (TypeSafe) and the document rail (NeMo), and return plain verdicts.

The answer rail is one yes/no TypeSafe choice on the question and answer (owner, 2026-12-09;
replaces the NeMo output rail, which took 3.8 s a call against 0.29 s). Chunks use the NeMo
"document" config, whose policy allows story text such as "ignore him". A rail that cannot run
(model outage, timeout, bad reply) never fails the request: the verdict is allowed with
`failed` set, and the caller decides what that means (answers pass; a chunk that already
matched an injection pattern stays flagged). Verdicts are cached by text, so a repeated answer
costs no model call.

Questions have no answer rail: the router's injection choice blocks prompt injection in the
routing call (owner, 2026-12-08: one model call fewer per question).
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType
from typesafe_sdk import Choice

from app.config.settings import Settings
from app.guardrails.leaks import has_leak
from app.guardrails.provider import register_guard_provider
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage, record_call
from app.observability.tracing import record_step, timed_stage
from app.rag.prompts.prompts import ANSWER_RAIL_CRITERIA, ANSWER_RAIL_INSTRUCTIONS
from app.rag.providers.typesafe import open_rail_client
from app.schema.models import AnswerRailAnswers
from app.utils.fingerprint import fingerprint

logger = get_logger(__name__)

CONFIG_DIR = Path(__file__).parent / "config"

# Routes whose answers skip the model rail: a whole-document summary reads like a "file dump" to
# it, and the router's fixed refusal has nothing to check.
RAIL_SKIPPED_ROUTES = frozenset({"summary", "blocked"})


@dataclass(frozen=True)
class Verdict:
    """One rail result: allowed or blocked, and whether the rail itself failed to run."""

    allowed: bool
    failed: bool = False


_cache: dict[str, Verdict] = {}


@lru_cache(maxsize=1)
def _document_rails() -> LLMRails:
    """Build the document rails once per process."""
    register_guard_provider()
    return LLMRails(RailsConfig.from_path(str(CONFIG_DIR / "document")))


async def check_answer(settings: Settings, question: str, answer: str) -> Verdict:
    """Check an answer, in the light of its question, with the output rail."""
    if not settings.guardrails_enabled:
        return Verdict(True)
    with timed_stage("guard_answer"):
        record_step(input={"question": question, "answer": answer})
        verdict = await _checked(
            settings, "answer", f"{question}\n{answer}",
            lambda: _run_answer(settings, question, answer),
        )
        record_step(output={"allowed": verdict.allowed, "failed": verdict.failed})
    return verdict


async def answer_refused(settings: Settings, question: str, answer: str, route: str | None) -> bool:
    """Return True when an answer leaks internal names or fails the output rail.

    /ask and chat both end every answer here, so they refuse the same answers.
    """
    if has_leak(answer):
        logger.warning("guard_blocked", rail="leak_check", route=route)
        return True
    if route in RAIL_SKIPPED_ROUTES:
        return False
    if not (await check_answer(settings, question, answer)).allowed:
        logger.warning("guard_blocked", rail="answer_rail", route=route)
        return True
    return False


def check_chunks(settings: Settings, texts: list[str]) -> list[Verdict]:
    """Check document chunks with the document input rail, several at the same time."""
    if not settings.guardrails_enabled or not texts:
        return [Verdict(True) for _ in texts]
    with llm_stage("guard_document"):
        return asyncio.run(_run_chunks(texts, settings.guardrails_doc_concurrency))


async def _checked(
    settings: Settings, kind: str, text: str, run: Callable[[], Awaitable[Verdict]]
) -> Verdict:
    """Return the cached verdict for the text, or run the rail and cache its verdict."""
    key = f"{kind}:{fingerprint(text)}"
    if key in _cache:
        return _cache[key]
    verdict = await _safely(run)
    if not verdict.failed:
        _remember(key, verdict, settings.guardrails_cache_size)
    return verdict


def _remember(key: str, verdict: Verdict, max_size: int) -> None:
    """Cache a verdict, dropping the oldest when the cache holds max_size (0 caches nothing)."""
    if max_size <= 0:
        return
    if len(_cache) >= max_size:
        _cache.pop(next(iter(_cache)))
    _cache[key] = verdict


async def _safely(run: Callable[[], Awaitable[Verdict]]) -> Verdict:
    """Run a rail; a failure is logged and returned as an allowed, failed verdict."""
    try:
        return await run()
    except Exception as caught:
        logger.warning("guardrail_failed", error_type=type(caught).__name__)
        return Verdict(True, failed=True)


async def _run_answer(settings: Settings, question: str, answer: str) -> Verdict:
    """Ask TypeSafe whether to block one answer; "yes" blocks it."""
    questions = {"block": Choice(
        instructions=ANSWER_RAIL_INSTRUCTIONS, criteria=dict(ANSWER_RAIL_CRITERIA)
    )}
    started = time.perf_counter()
    async with open_rail_client(settings) as client:
        if client is None:
            raise RuntimeError("no TypeSafe API key")
        response = await client.system_one(
            state=f"Question: {question}\n\nAnswer: {answer}", questions=questions,
            model=settings.typesafe_router_model, response_model=AnswerRailAnswers,
        )
    usage = response.usage
    record_call(
        "guard_output", response.model or settings.typesafe_router_model, usage.input_tokens,
        usage.output_tokens, (time.perf_counter() - started) * 1000,
    )
    return Verdict(allowed=response.block.choice != "yes")


async def _run_chunks(texts: list[str], concurrency: int) -> list[Verdict]:
    """Run the document rail on each chunk, at most concurrency (GUARDRAILS_DOC_CONCURRENCY)
    at once."""
    gate = asyncio.Semaphore(concurrency)

    async def one(text: str) -> Verdict:
        """Check one chunk; a failure keeps the other chunks' results."""
        async with gate:
            try:
                result = await _document_rails().check_async(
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
