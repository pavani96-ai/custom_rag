"""Answer a question by routing it to one pipeline.

The decision model picks the route. multistep questions go to plan-and-execute: a checked plan
of sub-questions, each answered by a table or document search, with failed steps blocking the
steps that depend on them. sql goes to one table. summary goes to the SummaryIndex
tree_summarize pipeline. hybrid uses document search. off_topic (about nothing in the
collection) gets the fixed refusal with no search (owner, 2026-12-08). A failed table answer,
a failed plan, and a failed summary return a 502 error, never a document-search answer:
document search cannot answer a table question (owner's decisions 2026-12-07). A router that is
still busy after its retries fails the question with 503, and an unusable router answer with
502; neither falls back to document search (owner, 2026-12-08). In chat, the final call of
multistep and summary answers streams; everything before it runs first.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from uuid import UUID

from fastapi import HTTPException

from app.config.settings import Settings
from app.db.collections import ready_documents
from app.db.database import Db
from app.observability import get_logger
from app.observability.metrics import record_query_route
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import (
    OFF_TOPIC_REPLY,
    ROUTER_INVALID,
    ROUTER_UNAVAILABLE,
    STATUS_SUMMARIZING,
)
from app.rag.providers.embedder import Embedder
from app.rag.providers.typesafe import build_decision_client
from app.rag.routing.classifier import (
    NO_TABLES_REASON,
    RouterAnswerInvalid,
    RouterUnavailable,
    classify_question,
    document_for,
)
from app.rag.routing.datasets import list_datasets
from app.rag.routing.rewriter import catalog_text
from app.rag.routing.search_scope import search_options
from app.rag.services.hybrid_pipeline import answer_documents
from app.rag.services.multistep_pipeline import (
    answer_multistep,
    stream_multistep,
)
from app.rag.services.sql_pipeline import answer_table
from app.rag.services.summary_pipeline import (
    answer_summary_route,
    stream_summary_route,
)
from app.schema.models import (
    Answer,
    DatasetSummary,
    DocumentSummary,
    RouteDecision,
    SearchIn,
)
from app.utils.chat_stream import ChatStatus, raise_in_stream

logger = get_logger(__name__)



@dataclass(frozen=True)
class RoutedChat:
    """A routed chat answer: the route that produced it and its stream of text.

    The stream may hold ChatStatus progress notes between pieces of text.
    """

    route: str
    deltas: Iterator[str | ChatStatus]


def routed_chat_answer(
    db: Db, embedder: Embedder, collection_id: UUID, query: str,
    settings: Settings, search: SearchIn | None = None,
) -> RoutedChat | None:
    """Return a routed answer with its route, or None for the document chat path.

    Returns None for the hybrid route, so the caller uses its document path; a failed table
    answer, plan, or routing is streamed as an error, never answered from the documents. search
    then carries the router's search options (multihop, spread, named document) so that path
    searches the same way /ask does. For summary and table answers every database read happens
    before this returns. Multistep plans and runs its steps while the response streams, on its
    own connection, sending ChatStatus notes as it goes; a failed plan is raised inside that
    stream as an error. Multistep answers have no passage citations in chat.
    """
    datasets = list_datasets(db, collection_id)
    documents = ready_documents(db, collection_id)
    try:
        decision = _decide(settings, query, datasets, documents)
    except HTTPException as error:
        return RoutedChat("unrouted", raise_in_stream(error))
    options = search_options(decision, documents, query)
    body = SearchIn(query=query, **options)
    if search is not None:
        for name, value in options.items():
            setattr(search, name, value)
    if decision.route == "off_topic":
        return RoutedChat("off_topic", iter([_refused_off_topic()]))
    if _uses_multistep(decision):
        deltas = stream_multistep(embedder, collection_id, body, datasets, documents, settings)
        return RoutedChat("multistep", deltas)
    if decision.route == "summary":
        deltas = stream_summary_route(db, settings, collection_id, decision, documents, query)
        return _routed("summary", _summary_status(decision, documents, deltas))
    if decision.route != "sql":
        return None
    try:
        answer = answer_table(db, settings, collection_id, query, decision, datasets)
    except HTTPException as error:
        return RoutedChat("sql", raise_in_stream(error))
    return RoutedChat("sql", iter([answer.answer]))


def _summary_status(
    decision: RouteDecision, documents: list[DocumentSummary], deltas: Iterator[str] | None,
) -> Iterator[str | ChatStatus] | None:
    """Put a "Writing the summary of <file>" note before the summary's text, when it has one."""
    document = document_for(decision, documents)
    if deltas is None or document is None:
        return deltas
    return chain([ChatStatus(STATUS_SUMMARIZING.format(filename=document.filename))], deltas)


def _refused_off_topic() -> str:
    """Log an off-topic refusal and return the fixed reply; nothing is searched."""
    logger.info("question_off_topic")
    return OFF_TOPIC_REPLY


def _routed(route: str, deltas: Iterator[str | ChatStatus] | None) -> RoutedChat | None:
    """Label a routed stream with its route, or return None when the route gave no stream."""
    return None if deltas is None else RoutedChat(route, deltas)


def answer_routed(
    db: Db, embedder: Embedder, collection_id: UUID, body: SearchIn,
    include_contexts: bool, settings: Settings,
) -> Answer:
    """Route the question and return the answer, labeled with the route that produced it."""
    datasets = list_datasets(db, collection_id)
    documents = ready_documents(db, collection_id)
    decision = _decide(settings, body.query, datasets, documents)
    record_query_route(decision.route)
    body = body.model_copy(update=search_options(decision, documents, body.query))
    answer = _routed_answer(
        db, embedder, collection_id, body, decision, datasets, documents, settings,
        include_contexts,
    )
    if answer is not None:
        return answer.model_copy(update={"route": decision.route})
    answer = answer_documents(db, embedder, collection_id, body, include_contexts, settings)
    return answer.model_copy(update={"route": "hybrid"})


def collection_catalog(db: Db, collection_id: UUID, settings: Settings) -> str:
    """Describe the collection's tables and documents for the question rewrite."""
    datasets = list_datasets(db, collection_id)
    return catalog_text(settings, datasets, ready_documents(db, collection_id))


def _uses_multistep(decision: RouteDecision) -> bool:
    """True when the router chose plan-and-execute."""
    return decision.route == "multistep"


def _decide(
    settings: Settings, question: str, datasets: list[DatasetSummary],
    documents: list[DocumentSummary],
) -> RouteDecision:
    """Ask the decision model for the route; a router that stays down raises HTTP 503.

    A busy router is retried by the SDK (ROUTER_MAX_RETRIES). A router that is still down, has
    no API key, or gives an answer that cannot be used fails the question (503 or 502); it is
    never answered by document search instead (owner, 2026-12-08). Only an empty collection
    (no tables, no documents) goes to document search, with nothing to route.
    """
    if not datasets and not documents:
        return RouteDecision(route="hybrid", reason=NO_TABLES_REASON)
    client = build_decision_client(settings)
    if client is None:
        logger.error("router_not_configured")
        raise HTTPException(status_code=503, detail=ROUTER_UNAVAILABLE)
    try:
        with timed_stage("route_decision"):
            return classify_question(
                client, settings.typesafe_router_model, question, datasets, documents,
                off_topic_min_confidence=settings.router_off_topic_min_confidence,
            )
    except RouterUnavailable:
        raise HTTPException(status_code=503, detail=ROUTER_UNAVAILABLE) from None
    except RouterAnswerInvalid:
        raise HTTPException(status_code=502, detail=ROUTER_INVALID) from None


def _routed_answer(
    db: Db, embedder: Embedder, collection_id: UUID, body: SearchIn,
    decision: RouteDecision, datasets: list[DatasetSummary], documents: list[DocumentSummary],
    settings: Settings, include_contexts: bool = False,
) -> Answer | None:
    """Answer with the decision's pipeline, or return None when that pipeline does not apply."""
    if decision.route == "off_topic":
        return Answer(answer=_refused_off_topic(), sources=[], retrieved_contexts=None)
    if _uses_multistep(decision):
        return answer_multistep(
            db, embedder, collection_id, body, datasets, documents, settings, include_contexts
        )
    if decision.route == "sql":
        return answer_table(db, settings, collection_id, body.query, decision, datasets)
    if decision.route == "summary":
        return answer_summary_route(db, settings, collection_id, decision, documents, body.query)
    return None


