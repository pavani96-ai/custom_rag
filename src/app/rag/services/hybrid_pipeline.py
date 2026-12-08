"""Hybrid route: scoped search (vector + BM25 + graph), rerank, and a cited answer.

Search runs over the collection's ready documents (or the router's named document, or each
document on its own for spread questions); a multihop question is split into parts first.
Functions here raise HTTPException for upstream failures (search or generation down).
"""

import json
from collections.abc import Callable, Iterator
from uuid import UUID

from fastapi import HTTPException
from google.auth.exceptions import GoogleAuthError
from google.genai import errors
from httpx import RequestError
from llama_index.core import VectorStoreIndex
from llama_index.core.base.llms.types import ChatResponse
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.llms.google_genai import GoogleGenAI
from opensearchpy import OpenSearch, OpenSearchException
from pydantic import ValidationError

from app.config.settings import Settings
from app.db.collections import ready_document_ids, ready_documents
from app.db.conversations import collection_prompt_settings
from app.db.database import Db
from app.exception_handling.exceptions import EmbeddingError, RerankError
from app.guardrails.untrusted import drop_excluded, model_text
from app.observability import get_logger
from app.observability.metrics import llm_stage, record_provider_error
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import (
    GENERATION_UNAVAILABLE,
    INSUFFICIENT_EVIDENCE,
    QUESTION_SPLIT_PROMPT,
    SEARCH_UNAVAILABLE,
    SYSTEM_INSTRUCTION,
    with_style,
)
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import JinaLlamaEmbedding, build_llm, json_chat, make_messages
from app.rag.retrieval.retrieval import (
    fused_search,
    rerank_part_searches,
    rerank_passages,
    to_passage,
)
from app.rag.storage.vectorstore import build_vector_store, search_client
from app.rag.structured.table_ingest import is_table_file
from app.schema.models import (
    Answer,
    CitedPassage,
    GeneratedAnswer,
    Passage,
    QuestionParts,
    SearchIn,
)
from app.utils.chat_stream import stream_answer, strip_citation_markers

logger = get_logger(__name__)


def _log_provider_failure(stage: str, exc: BaseException) -> None:
    """Log which stage failed and the underlying provider error behind a 503."""
    cause = exc.__cause__ or exc
    logger.error("provider_failed", stage=stage, error=f"{type(cause).__name__}: {cause}"[:500])


def search_passages(
    db: Db, collection_id: UUID, body: SearchIn, embedder: Embedder,
    settings: Settings,
) -> list[Passage]:
    """Rank passages from ready documents in the collection. 503 when search is unavailable.

    body.document_id narrows the search to that ready document. A spread question searches each
    ready text document on its own (table files are left out: their cards are not text).
    """
    document_ids = _scoped_documents(db, collection_id, body)
    if not document_ids:
        return []
    try:
        return _run_search(str(collection_id), document_ids, body, embedder, settings)
    except EmbeddingError as exc:
        _log_provider_failure("search_embed", exc)
        record_provider_error("jina", exc.__cause__ or exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OpenSearchException as exc:
        _log_provider_failure("search_opensearch", exc)
        raise HTTPException(status_code=503, detail=SEARCH_UNAVAILABLE) from exc


def search_reranked(
    db: Db, collection_id: UUID, body: SearchIn, embedder: Embedder,
    settings: Settings,
) -> list[Passage]:
    """Return the top body.top_k passages: fused candidates, reranked against the question."""
    candidates = body.model_copy(update={"top_k": settings.rerank_candidates})
    passages = search_passages(db, collection_id, candidates, embedder, settings)
    ranked = rerank_sources(passages, body.query, body.top_k, settings, body.multihop)
    return [source.passage for source in ranked]


def _scoped_documents(db: Db, collection_id: UUID, body: SearchIn) -> list[str]:
    """Return the ready documents to search: the named one, the text ones (spread), or all."""
    if body.spread:
        documents = ready_documents(db, collection_id)
        return [d.document_id for d in documents if not is_table_file(d.filename)]
    document_ids = ready_document_ids(db, collection_id)
    named = None if body.document_id is None else str(body.document_id)
    if named in document_ids:
        return [named]
    return document_ids


def _run_search(
    collection_id: str, document_ids: list[str], body: SearchIn, embedder: Embedder,
    settings: Settings,
) -> list[Passage]:
    """Open the search client, run the vector and BM25 branches, and return fused passages."""
    embed_model = JinaLlamaEmbedding(
        embedder, embedder, settings.embed_batch_size, settings.jina_embedding_model
    )
    with search_client(settings) as client:
        store = build_vector_store(client, embedder.dimension, settings)
        index = VectorStoreIndex.from_vector_store(store, embed_model=embed_model)
        if body.spread and len(document_ids) > 1:
            bundle = QueryBundle(
                query_str=body.query, embedding=embed_model.get_query_embedding(body.query)
            )
            matches = _spread_search(
                index, client, collection_id, document_ids, body, bundle, settings
            )
        else:
            matches = fused_search(
                index, client, collection_id, document_ids, body.top_k, body.query, settings,
                multihop=body.multihop,
            )
    return drop_excluded([to_passage(match) for match in matches], settings)


def _spread_search(
    index: VectorStoreIndex, client: OpenSearch, collection_id: str, document_ids: list[str],
    body: SearchIn, bundle: QueryBundle, settings: Settings,
) -> list[NodeWithScore]:
    """Search each document on its own with the bundle's one embedding; merge the results."""
    matches: list[NodeWithScore] = []
    for document_id in document_ids:
        matches += fused_search(
            index, client, collection_id, [document_id], settings.spread_candidates_per_document,
            bundle, settings, multihop=body.multihop,
        )
    return matches


def rerank_sources(
    passages: list[Passage], query: str, top_n: int, settings: Settings, multihop: bool = False,
) -> list[CitedPassage]:
    """Rerank passages for citation. Empty input gives no sources. 503 when reranking fails.

    A multihop question gets the wider neighbor window. /ask, chat, and search all rerank the
    same way; a spread question differs only in its search (each document on its own).
    """
    if not passages:
        return []
    return _logged_rerank(
        lambda: rerank_passages(passages, query, top_n, settings, multihop), passages
    )


def rerank_part_sources(
    searches: list[tuple[str, list[Passage]]], settings: Settings, multihop: bool = False,
) -> list[CitedPassage]:
    """Rerank a split question's searches, each against its own question. 503 on failure."""
    passages = [passage for _, found in searches for passage in found]
    if not passages:
        return []
    return _logged_rerank(
        lambda: rerank_part_searches(searches, settings.answer_top_k, settings, multihop),
        passages,
    )


def _logged_rerank(
    rerank: Callable[[], list[CitedPassage]], passages: list[Passage]
) -> list[CitedPassage]:
    """Run a rerank, log the candidate and kept chunk IDs, and turn a failure into a 503."""
    try:
        ranked = rerank()
    except RerankError as exc:
        _log_provider_failure("rerank", exc)
        record_provider_error("jina", exc.__cause__ or exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info(
        "rerank_candidates", candidate_chunk_ids=[str(p.chunk_id) for p in passages],
        reranked_chunk_ids=[str(source.passage.chunk_id) for source in ranked],
    )
    return ranked


def generate_answer(
    db: Db, collection_id: UUID, question: str, sources: list[CitedPassage],
    settings: Settings,
) -> GeneratedAnswer:
    """Ask Gemini for a structured, cited answer. 502 when the reply does not parse."""
    preferences = collection_prompt_settings(db, collection_id)
    response = _call_structured_llm(settings, preferences, question, sources)
    try:
        return GeneratedAnswer.model_validate_json(response.message.content or "")
    except ValidationError:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid answer.") from None


def _answer_llm(settings: Settings) -> GoogleGenAI:
    """Return the answer model with the answer thinking level, for /ask and chat answers."""
    return build_llm(settings, thinking_level=settings.answer_thinking_level)


def _call_structured_llm(
    settings: Settings, preferences: dict, question: str, sources: list[CitedPassage],
) -> ChatResponse:
    """Send the question and passages to Gemini with a JSON response schema."""
    try:
        with llm_stage("answer"):
            response = _answer_llm(settings).chat(
                make_messages(
                    with_style(SYSTEM_INSTRUCTION, preferences),
                    _question_payload(question, sources),
                ),
                generation_config={
                    "response_mime_type": "application/json",
                    "response_schema": GeneratedAnswer,
                },
            )
    except (errors.APIError, GoogleAuthError, RequestError) as exc:
        _log_provider_failure("answer_generation", exc)
        record_provider_error("gemini", exc)
        raise HTTPException(status_code=503, detail=GENERATION_UNAVAILABLE) from exc
    return response


def _question_payload(question: str, sources: list[CitedPassage]) -> str:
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
    generated: GeneratedAnswer, sources: list[CitedPassage], include_contexts: bool
) -> Answer:
    """Check the citations in a generated answer and build the response."""
    retrieved_contexts = sources if include_contexts else None
    source_ids = list(dict.fromkeys(generated.source_ids))
    if not source_ids:
        return Answer(
            answer=INSUFFICIENT_EVIDENCE, sources=[], retrieved_contexts=retrieved_contexts
        )
    valid_sources = all(1 <= index <= len(sources) for index in source_ids)
    if not generated.answer.strip() or not valid_sources:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid cited answer.")
    return Answer(
        answer=strip_citation_markers(generated.answer),
        sources=[sources[index - 1] for index in source_ids], retrieved_contexts=retrieved_contexts,
    )


def retrieve_for_question(
    db: Db, embedder: Embedder, collection_id: UUID, query: str,
    settings: Settings, multihop: bool = False, options: SearchIn | None = None,
) -> list[CitedPassage]:
    """Return the reranked passages that may support an answer. Empty when nothing matched.

    options carries the router's search choices (spread, named document).
    """
    base = options or SearchIn(query=query)
    body = base.model_copy(update={"query": query, "multihop": multihop or base.multihop})
    return retrieve_sources(db, collection_id, body, embedder, settings)


def retrieve_sources(
    db: Db, collection_id: UUID, body: SearchIn, embedder: Embedder, settings: Settings,
    split: bool = True,
) -> list[CitedPassage]:
    """Search and rerank for body.query; a split question also searches each of its parts.

    split allows the question split (rag/retrieval/question_parts.py) for a multihop question;
    a plan step passes False, since the planner already wrote it as one sub-question.
    """
    candidates = body.model_copy(update={"top_k": settings.rerank_candidates})
    parts = split_question(settings, body.query) if split and wants_split(settings, body) else []
    passages = search_passages(db, collection_id, candidates, embedder, settings)
    if not parts:
        return rerank_sources(passages, body.query, settings.answer_top_k, settings, body.multihop)
    searches = [(body.query, passages)] + [
        (part, _part_passages(db, collection_id, candidates, part, embedder, settings))
        for part in parts
    ]
    return rerank_part_sources(searches, settings, body.multihop)


def _part_passages(
    db: Db, collection_id: UUID, candidates: SearchIn, part: str, embedder: Embedder,
    settings: Settings,
) -> list[Passage]:
    """Search one part of a split question, for QUESTION_PART_CANDIDATES candidates."""
    body = candidates.model_copy(update={"query": part, "top_k": settings.question_part_candidates})
    return search_passages(db, collection_id, body, embedder, settings)


def answer_deltas(
    llm: GoogleGenAI | None, contents: str, sources: list[CitedPassage], instruction: str
) -> Iterator[str]:
    """Yield answer text. With no passages there is nothing to send to the model."""
    if not sources or llm is None:
        yield INSUFFICIENT_EVIDENCE
        return
    yield from stream_answer(llm, contents, instruction)


def answer_documents(
    db: Db, embedder: Embedder, collection_id: UUID, body: SearchIn,
    include_contexts: bool, settings: Settings, split: bool = True,
) -> Answer:
    """Answer from the document passages: search, rerank, then a cited answer.

    split allows the question split for a multihop question (retrieve_sources); plan steps
    pass False.
    """
    sources = retrieve_sources(db, collection_id, body, embedder, settings, split)
    if not sources:
        return Answer(
            answer=INSUFFICIENT_EVIDENCE, sources=[],
            retrieved_contexts=[] if include_contexts else None,
        )
    with timed_stage("generation"):
        generated = generate_answer(db, collection_id, body.query, sources, settings)
    return answer_from_generated(generated, sources, include_contexts)


# Question split: a multihop question becomes short parts, each searched and reranked.

def wants_split(settings: Settings, body: SearchIn) -> bool:
    """True for a multihop question that is not a spread (several documents) search."""
    return settings.question_split_enabled and body.multihop and not body.spread


def split_question(settings: Settings, question: str) -> list[str]:
    """Return the question's parts as search questions, or none when the call fails.

    Parts equal to the question are dropped, so an empty list means: search the question only.
    """
    try:
        with timed_stage("question_split"):
            reply = _ask_model(settings, question)
    except Exception as caught:  # any provider error: search the question as it is
        logger.warning("question_split_failed", error_type=type(caught).__name__)
        return []
    parts = clean_parts(reply, question, settings.question_split_max_parts)
    logger.info("question_split", parts=len(parts))
    return parts


def clean_parts(reply: str, question: str, max_parts: int) -> list[str]:
    """Return the reply's distinct non-empty parts unlike the question, up to max_parts."""
    try:
        parsed = QuestionParts.model_validate_json(reply)
    except ValidationError:
        logger.warning("question_split_unusable")
        return []
    parts: list[str] = []
    for part in parsed.parts:
        text = " ".join(part.split())
        if text and text.casefold() != question.casefold() and text not in parts:
            parts.append(text)
    return parts[:max_parts]


def _ask_model(settings: Settings, question: str) -> str:
    """Send the split prompt to the small model and return its JSON reply."""
    model = settings.question_split_model or settings.gemini_summary_model
    llm = build_llm(settings, model, settings.rewrite_thinking_level)
    prompt = QUESTION_SPLIT_PROMPT.format(
        max_parts=settings.question_split_max_parts, question=json.dumps(question)
    )
    with llm_stage("question_split"):
        return json_chat(llm, prompt, QuestionParts)
