"""Hybrid route: scoped search (vector + BM25 + graph), rerank, and a cited answer.

Search runs over the collection's ready documents (or the router's named document); a multihop
question's passages are checked after the first search and a missing fact is searched for.
Functions here raise HTTPException for upstream failures (search or generation down).
"""

import json
from collections.abc import AsyncIterator
from uuid import UUID

from fastapi import HTTPException
from llama_index.core.base.llms.types import ChatResponse
from llama_index.core.llms import LLM
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError

from app.config.settings import Settings
from app.db import embedding_profile
from app.db.collections import ready_document_ids, ready_documents
from app.db.conversations import collection_prompt_settings
from app.db.database import AsyncDb
from app.exception_handling.exceptions import EmbeddingError, RerankError, StaleIndexError
from app.guardrails.untrusted import drop_excluded, model_text
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage, record_provider_error
from app.observability.tracing import timed_stage
from app.rag.prompts import prompts
from app.rag.providers import profiles
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import GENERATION_ERRORS, build_llm, make_messages
from app.rag.providers.reranker import VERTEX_RANK_PROVIDER
from app.rag.retrieval import retrieval
from app.rag.routing.catalog import files_line, no_evidence_text
from app.rag.services import sufficiency
from app.rag.storage.chunk_store import get_async_chunk_store
from app.schema import models
from app.utils.chat_stream import stream_answer, strip_citation_markers
from app.utils.concurrency import gather_all

logger = get_logger(__name__)


async def search_passages(
    db: AsyncDb, collection_id: UUID, body: models.SearchIn, embedder: Embedder,
    settings: Settings,
) -> list[models.Passage]:
    """Rank passages from ready documents in the collection. 503 when search is unavailable.

    body.document_id narrows the search to that ready document.
    """
    document_ids = await _scoped_documents(db, collection_id, body)
    if not document_ids:
        return []
    profile = await _search_profile(db, collection_id, settings)
    try:
        return await _run_search(
            str(collection_id), document_ids, body, embedder, settings, profile
        )
    except EmbeddingError as exc:
        cause = exc.__cause__ or exc
        logger.error(
            "provider_failed", stage="search_embed",
            error=f"{type(cause).__name__}: {cause}"[:500],
        )
        record_provider_error(VERTEX_RANK_PROVIDER, cause)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (Neo4jError, DriverError) as exc:
        cause = exc.__cause__ or exc
        logger.error(
            "provider_failed", stage="search_neo4j",
            error=f"{type(cause).__name__}: {cause}"[:500],
        )
        raise HTTPException(status_code=503, detail=prompts.SEARCH_UNAVAILABLE) from exc


async def search_reranked(
    db: AsyncDb, collection_id: UUID, body: models.SearchIn, embedder: Embedder,
    settings: Settings,
) -> list[models.Passage]:
    """Return the top body.top_k passages: fused candidates, reranked against the question.

    A multihop request (the QueryMesh agents send one for a question that links several facts)
    takes the router's path: the passage check and a search for what is missing, the rankings
    taken in turn (retrieve_sources), cut to top_k.
    """
    if body.multihop:
        sources = await retrieve_sources(db, collection_id, body, embedder, settings)
        return [source.passage for source in sources[: body.top_k]]
    candidates = body.model_copy(update={"top_k": settings.rerank_candidates})
    passages = await search_passages(db, collection_id, candidates, embedder, settings)
    ranked = await rerank_sources(passages, body.query, body.top_k, settings, body.multihop)
    return [source.passage for source in ranked]


async def _scoped_documents(db: AsyncDb, collection_id: UUID, body: models.SearchIn) -> list[str]:
    """Return the ready documents to search: the named one, or all."""
    document_ids = await ready_document_ids(db, collection_id)
    named = None if body.document_id is None else str(body.document_id)
    if named in document_ids:
        return [named]
    return document_ids


async def _search_profile(
    db: AsyncDb, collection_id: UUID, settings: Settings
) -> profiles.EmbeddingProfile | None:
    """Return the collection's embedding profile, or None while it uses the default one."""
    stored = await embedding_profile.collection_profile_id(db, collection_id)
    if stored == profiles.DEFAULT_PROFILE:
        return None
    profile = profiles.profile_for(settings, stored, True)
    return None if profile.profile_id == profiles.DEFAULT_PROFILE else profile


async def _run_search(
    collection_id: str, document_ids: list[str], body: models.SearchIn, embedder: Embedder,
    settings: Settings, profile: profiles.EmbeddingProfile | None = None,
) -> list[models.Passage]:
    """Run the vector, keyword and graph branches and return the fused passages."""
    store = get_async_chunk_store(settings)
    matches = await retrieval.fused_search(
        store, embedder, collection_id, document_ids, body.top_k, body.query, settings,
        multihop=body.multihop, profile=profile,
    )
    try:
        passages = [retrieval.to_passage(match) for match in matches]
    except StaleIndexError as exc:
        logger.warning("stale_index", collection_id=collection_id)
        raise HTTPException(status_code=409, detail=prompts.STALE_INDEX) from exc
    return drop_excluded(passages, settings)


async def rerank_sources(
    passages: list[models.Passage], query: str, top_n: int, settings: Settings,
    multihop: bool = False,
) -> list[models.CitedPassage]:
    """Rerank passages for citation. Empty input gives no sources. 503 when reranking fails.

    A multihop question gets the wider neighbor window. /ask, chat, and search all rerank the
    same way.
    """
    if not passages:
        return []
    try:
        ranked = await retrieval.rerank_passages(passages, query, top_n, settings, multihop)
    except RerankError as exc:
        cause = exc.__cause__ or exc
        logger.error(
            "provider_failed", stage="rerank",
            error=f"{type(cause).__name__}: {cause}"[:500],
        )
        record_provider_error(VERTEX_RANK_PROVIDER, cause)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info(
        "rerank_candidates", candidate_chunk_ids=[str(p.chunk_id) for p in passages],
        reranked_chunk_ids=[str(source.passage.chunk_id) for source in ranked],
    )
    return ranked


async def rerank_part_sources(
    searches: list[tuple[str, list[models.Passage]]], settings: Settings, multihop: bool = False,
) -> list[models.CitedPassage]:
    """Rerank a question's searches, each against its own question. 503 on failure."""
    passages = [passage for _, found in searches for passage in found]
    if not passages:
        return []
    try:
        ranked = await retrieval.rerank_part_searches(
            searches, settings.answer_top_k, settings, multihop
        )
    except RerankError as exc:
        cause = exc.__cause__ or exc
        logger.error(
            "provider_failed", stage="rerank",
            error=f"{type(cause).__name__}: {cause}"[:500],
        )
        record_provider_error(VERTEX_RANK_PROVIDER, cause)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info(
        "rerank_candidates", candidate_chunk_ids=[str(p.chunk_id) for p in passages],
        reranked_chunk_ids=[str(source.passage.chunk_id) for source in ranked],
    )
    return ranked


async def generate_answer(
    db: AsyncDb, collection_id: UUID, question: str, sources: list[models.CitedPassage],
    settings: Settings,
) -> models.GeneratedAnswer:
    """Ask Gemini for a structured, cited answer. 502 when the reply does not parse."""
    preferences = await collection_prompt_settings(db, collection_id)
    instruction = await answer_instruction(
        db, collection_id, settings, prompts.SYSTEM_INSTRUCTION, preferences
    )
    response = await _call_structured_llm(settings, instruction, question, sources)
    try:
        return models.GeneratedAnswer.model_validate_json(response.message.content or "")
    except ValidationError:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid answer.") from None


def _answer_llm(settings: Settings) -> LLM:
    """Return the answer model with the answer thinking level, for /ask and chat answers."""
    return build_llm(settings, thinking_level=settings.answer_thinking_level)


async def _call_structured_llm(
    settings: Settings, instruction: str, question: str, sources: list[models.CitedPassage],
) -> ChatResponse:
    """Send the question and passages to Gemini with a JSON response schema."""
    try:
        with llm_stage("answer"):
            response = await _answer_llm(settings).achat(
                make_messages(instruction, _question_payload(question, sources)),
                generation_config={
                    "response_mime_type": "application/json",
                    "response_schema": models.GeneratedAnswer,
                },
            )
    except GENERATION_ERRORS as exc:
        cause = exc.__cause__ or exc
        logger.error(
            "provider_failed", stage="answer_generation",
            error=f"{type(cause).__name__}: {cause}"[:500],
        )
        record_provider_error("gemini", cause)
        raise HTTPException(status_code=503, detail=prompts.GENERATION_UNAVAILABLE) from exc
    return response


def _question_payload(question: str, sources: list[models.CitedPassage]) -> str:
    """Serialize the numbered passages, then the question, as the model's user message.

    The question goes last: passages that repeat between questions then form a shared prefix
    that Gemini's prompt cache can reuse.
    """
    return json.dumps(
        {
            "passages": [
                {"source_id": source.source_id, "text": model_text(source.passage)}
                for source in sources
            ],
            "question": question,
        }
    )


def answer_from_generated(
    generated: models.GeneratedAnswer, sources: list[models.CitedPassage], include_contexts: bool
) -> models.Answer:
    """Check the citations in a generated answer and build the response."""
    retrieved_contexts = sources if include_contexts else None
    source_ids = list(dict.fromkeys(generated.source_ids))
    if not source_ids:
        return models.Answer(
            answer=prompts.INSUFFICIENT_EVIDENCE, sources=[], retrieved_contexts=retrieved_contexts
        )
    valid_sources = all(1 <= index <= len(sources) for index in source_ids)
    if not generated.answer.strip() or not valid_sources:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid cited answer.")
    return models.Answer(
        answer=strip_citation_markers(generated.answer),
        sources=[sources[index - 1] for index in source_ids], retrieved_contexts=retrieved_contexts,
    )


async def retrieve_for_question(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, query: str,
    settings: Settings, multihop: bool = False, options: models.SearchIn | None = None,
) -> list[models.CitedPassage]:
    """Return the reranked passages that may support an answer. Empty when nothing matched.

    options carries the router's search choices (multihop, named document).
    """
    base = options or models.SearchIn(query=query)
    body = base.model_copy(update={"query": query, "multihop": multihop or base.multihop})
    return await retrieve_sources(db, collection_id, body, embedder, settings)


async def retrieve_sources(
    db: AsyncDb, collection_id: UUID, body: models.SearchIn, embedder: Embedder, settings: Settings,
    check: bool = True,
) -> list[models.CitedPassage]:
    """Search and rerank for body.query; a multihop question's passages are then checked.

    When the check (rag/services/sufficiency.py) names facts the passages lack, each is searched
    and reranked on its own and the rankings are taken in turn with the question's. check allows
    that for a multihop question; a plan step passes False, since the planner already wrote it
    as one narrow sub-question.
    """
    candidates = body.model_copy(update={"top_k": settings.rerank_candidates})
    passages = await search_passages(db, collection_id, candidates, embedder, settings)
    sources = await rerank_sources(
        passages, body.query, settings.answer_top_k, settings, body.multihop
    )
    if not (check and body.multihop):
        return sources
    missing = await sufficiency.missing_questions(settings, body.query, sources)
    if not missing:
        return sources
    found = await gather_all(*(
        _part_passages(db, collection_id, candidates, part, embedder, settings)
        for part in missing
    ))
    searches = [(body.query, passages), *zip(missing, found, strict=True)]
    return await rerank_part_sources(searches, settings, body.multihop)


async def _part_passages(
    db: AsyncDb, collection_id: UUID, candidates: models.SearchIn, part: str, embedder: Embedder,
    settings: Settings,
) -> list[models.Passage]:
    """Search one missing fact as its own question, for QUESTION_PART_CANDIDATES candidates."""
    body = candidates.model_copy(update={"query": part, "top_k": settings.question_part_candidates})
    return await search_passages(db, collection_id, body, embedder, settings)


async def answer_deltas(
    llm: LLM | None, contents: str, sources: list[models.CitedPassage], instruction: str,
    empty_reply: str = prompts.INSUFFICIENT_EVIDENCE,
) -> AsyncIterator[str]:
    """Yield answer text. With no passages there is nothing to send to the model."""
    if not sources or llm is None:
        yield empty_reply
        return
    async for piece in stream_answer(llm, contents, instruction):
        yield piece


async def answer_documents(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, body: models.SearchIn,
    include_contexts: bool, settings: Settings, check: bool = True,
) -> models.Answer:
    """Answer from the document passages: search, rerank, then a cited answer.

    check allows the passage check for a multihop question (retrieve_sources); plan steps
    pass False.
    """
    sources = await retrieve_sources(db, collection_id, body, embedder, settings, check)
    if not sources:
        return models.Answer(
            answer=await no_evidence_reply(db, collection_id, settings), sources=[],
            retrieved_contexts=[] if include_contexts else None,
        )
    with timed_stage("generation"):
        generated = await generate_answer(db, collection_id, body.query, sources, settings)
    answer = answer_from_generated(generated, sources, include_contexts)
    if answer.answer == prompts.INSUFFICIENT_EVIDENCE:
        answer.answer = await no_evidence_reply(db, collection_id, settings)
    return answer


async def answer_instruction(
    db: AsyncDb, collection_id: UUID, settings: Settings, base: str, preferences: dict
) -> str:
    """Return the answer instruction: the style, then the collection's file names."""
    documents = await ready_documents(db, collection_id)
    line = files_line(documents, settings.no_evidence_documents)
    return prompts.with_style(base, preferences) + (f"\n\n{line}" if line else "")


async def no_evidence_reply(db: AsyncDb, collection_id: UUID, settings: Settings) -> str:
    """Return the no-evidence reply with the collection's file names (owner, 2026-12-11)."""
    documents = await ready_documents(db, collection_id)
    return no_evidence_text(documents, settings.no_evidence_documents)
