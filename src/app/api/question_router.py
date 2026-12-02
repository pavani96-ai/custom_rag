"""Answer a question by routing it: documents, one table, or a composed question with parts.

Parallel parts run at the same time, each on its own database connection. Multistep parts run in
order, and each part sees the answer to the one before it. Routing failures never fail the turn:
the question then uses document search. A failing part is marked as unanswered, not fatal.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from uuid import UUID

import psycopg

from app.api.answer_pipeline import (
    answer_from_generated,
    generate_answer,
    rerank_sources,
    search_passages,
)
from app.config.settings import Settings
from app.observability import get_logger
from app.rag.prompts.prompts import INSUFFICIENT_EVIDENCE
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import build_llm
from app.rag.routing.classifier import (
    NO_TABLES_REASON,
    classify_question,
    table_for,
    table_for_number,
)
from app.rag.routing.composed import (
    PART_FAILED,
    Part,
    chained_question,
    collect_sources,
    combine_parts,
)
from app.rag.routing.datasets import list_datasets
from app.rag.structured.query import answer_from_dataset
from app.schema.models import (
    Answer,
    DatasetSummary,
    RouteDecision,
    SearchIn,
    SubQuestion,
)

logger = get_logger(__name__)

ROUTING_FAILED = "Routing failed, so the question uses document search."

# A part with its table name. The table name is None for a document part.
Step = tuple[SubQuestion, str | None]


def routed_table_answer(
    conn: psycopg.Connection, settings: Settings, collection_id: UUID, question: str
) -> str | None:
    """Return the table answer text when the router picks one table, else None.

    Composed and document questions return None, so the caller uses its document path.
    """
    datasets = list_datasets(conn, collection_id)
    decision = _decide(settings, question, datasets)
    if decision.route != "table":
        return None
    answer = _answer_table(conn, settings, collection_id, question, decision, datasets)
    return answer.answer if answer is not None else None


def answer_routed(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    include_contexts: bool,
    settings: Settings,
) -> Answer:
    """Route the question and return the answer for its route."""
    datasets = list_datasets(conn, collection_id)
    decision = _decide(settings, body.query, datasets)
    if decision.route in ("parallel", "multistep") and decision.sub_questions:
        return _answer_composed(conn, embedder, collection_id, body, decision, datasets, settings)
    if decision.route == "table":
        table_answer = _answer_table(conn, settings, collection_id, body.query, decision, datasets)
        if table_answer is not None:
            return table_answer
    return answer_documents(conn, embedder, collection_id, body, include_contexts, settings)


def _decide(settings: Settings, question: str, datasets: list[DatasetSummary]) -> RouteDecision:
    """Classify the question. A failure to build or call the router means document search."""
    if not datasets:
        return RouteDecision(route="documents", reason=NO_TABLES_REASON)
    try:
        llm = build_llm(settings, settings.gemini_router_model)
        return classify_question(llm, question, datasets)
    except Exception:
        logger.exception("route_decision_failed")
        return RouteDecision(route="documents", reason=ROUTING_FAILED)


def _answer_table(
    conn: psycopg.Connection,
    settings: Settings,
    collection_id: UUID,
    question: str,
    decision: RouteDecision,
    datasets: list[DatasetSummary],
) -> Answer | None:
    """Answer from the chosen table, or return None when no table was named or it fails."""
    table_name = table_for(decision, datasets)
    if table_name is None:
        return None
    text = _table_text(settings, conn, collection_id, table_name, question)
    if text is None:
        return None
    return Answer(answer=text, sources=[], retrieved_contexts=None)


def _table_text(
    settings: Settings,
    conn: psycopg.Connection,
    collection_id: UUID,
    table_name: str,
    question: str,
) -> str | None:
    """Return the table's answer text, or None when the table is absent or the query fails."""
    try:
        result = answer_from_dataset(
            settings=settings,
            llm=build_llm(settings),
            app_conn=conn,
            collection_id=collection_id,
            table_name=table_name,
            question=question,
        )
    except Exception:
        logger.exception("table_answer_failed", table_name=table_name)
        return None
    return None if result is None else result.answer


def answer_documents(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    include_contexts: bool,
    settings: Settings,
) -> Answer:
    """Answer from the document passages: search, rerank, then a cited answer."""
    candidates = body.model_copy(update={"top_k": 20})
    passages = search_passages(conn, collection_id, candidates, embedder, settings)
    if not passages:
        return Answer(
            answer=INSUFFICIENT_EVIDENCE,
            sources=[],
            retrieved_contexts=[] if include_contexts else None,
        )
    sources = rerank_sources(passages, body.query, min(body.top_k, 5), settings)
    generated = generate_answer(conn, collection_id, body.query, sources, settings)
    return answer_from_generated(generated, sources, include_contexts)


def _answer_composed(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    decision: RouteDecision,
    datasets: list[DatasetSummary],
    settings: Settings,
) -> Answer:
    """Answer each part (in parallel or in order), then write one answer from the parts."""
    steps = _steps(decision.sub_questions, datasets)
    if decision.route == "parallel":
        parts = _run_parallel(settings, embedder, collection_id, body, steps)
    else:
        parts = _run_chain(conn, embedder, collection_id, body, steps, settings)
    text = combine_parts(settings=settings, question=body.query, parts=parts)
    return Answer(answer=text, sources=collect_sources(parts), retrieved_contexts=None)


def _steps(parts: list[SubQuestion], datasets: list[DatasetSummary]) -> list[Step]:
    """Pair each part with the table it reads from, or None for a document part."""
    return [
        (part, table_for_number(part.dataset_number, datasets) if part.source == "table" else None)
        for part in parts
    ]


def _run_parallel(
    settings: Settings,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    steps: list[Step],
) -> list[Part]:
    """Run every part at once, each on its own connection, and keep the parts in order."""
    with ThreadPoolExecutor(max_workers=len(steps)) as pool:
        futures = [
            pool.submit(_run_isolated, settings, embedder, collection_id, body, step)
            for step in steps
        ]
        return [future.result() for future in futures]


def _run_isolated(
    settings: Settings,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    step: Step,
) -> Part:
    """Answer one part on its own connection. A connection failure marks the part unanswered."""
    try:
        with _open_branch_connection(settings) as conn:
            return _safe_part(conn, embedder, collection_id, body, step, settings)
    except Exception:
        logger.exception("composed_connection_failed")
        return Part(answer=PART_FAILED)


@contextmanager
def _open_branch_connection(settings: Settings) -> Iterator[psycopg.Connection]:
    """Open an autocommit connection for one parallel part and close it afterwards."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        yield conn


def _run_chain(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    steps: list[Step],
    settings: Settings,
) -> list[Part]:
    """Run the parts in order. Each part after the first also gets the previous answer."""
    parts: list[Part] = []
    for part, table_name in steps:
        current = part
        if parts:
            current = part.model_copy(
                update={"text": chained_question(part.text, parts[-1].answer)}
            )
        step = (current, table_name)
        parts.append(_safe_part(conn, embedder, collection_id, body, step, settings))
    return parts


def _safe_part(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    step: Step,
    settings: Settings,
) -> Part:
    """Answer one part. An error marks the part unanswered so the other parts still count."""
    try:
        return _answer_part(conn, embedder, collection_id, body, step, settings)
    except Exception:
        logger.exception("composed_part_failed")
        return Part(answer=PART_FAILED)


def _answer_part(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    body: SearchIn,
    step: Step,
    settings: Settings,
) -> Part:
    """Answer a table part from its table, falling back to documents. Document parts search."""
    part, table_name = step
    if table_name is not None:
        text = _table_text(settings, conn, collection_id, table_name, part.text)
        if text is not None:
            return Part(answer=text)
    doc_body = body.model_copy(update={"query": part.text})
    answer = answer_documents(conn, embedder, collection_id, doc_body, False, settings)
    return Part(answer=answer.answer, sources=answer.sources)
