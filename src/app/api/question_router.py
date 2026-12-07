"""Answer a question by routing it to one pipeline.

The decision model picks the route. multistep questions go to plan-and-execute: a checked plan
of sub-questions, each answered by a table or document search, with failed steps blocking the
steps that depend on them. sql goes to one table. summary goes to the SummaryIndex
tree_summarize pipeline. hybrid uses document search. A failed table answer, a failed plan,
and a failed summary return a 502 error, never a document-search answer: document search cannot
answer a table question (owner's decisions 2026-12-07). Routing failures never fail the turn.
In chat, the final call of multistep and summary answers streams; everything before it runs
first.
"""

import re
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from uuid import UUID

import psycopg
from fastapi import HTTPException

from app.api.answer_pipeline import (
    answer_from_generated,
    generate_answer,
    rerank_sources,
    search_passages,
)
from app.config.settings import Settings
from app.db.collections import ready_documents
from app.guardrails.untrusted import user_question
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.observability.metrics import record_query_route
from app.observability.tracing import timed_stage
from app.rag.graph.broad_search import answer_broad, relevant_reports, stream_broad
from app.rag.prompts.prompts import EXTRACT_VALUE_PROMPT, INSUFFICIENT_EVIDENCE, OFF_TOPIC_REPLY
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import build_plan_llm
from app.rag.providers.typesafe import build_decision_client
from app.rag.routing.classifier import (
    NO_TABLES_REASON,
    classify_question,
    document_for,
    table_for,
    table_for_number,
)
from app.rag.routing.datasets import list_datasets, table_aliases
from app.rag.routing.executor import (
    StepResult,
    StepRunner,
    iter_plan,
    run_plan,
    synthesize,
    synthesize_stream,
    used_as_input,
    value_text,
)
from app.rag.routing.planner import plan_question
from app.rag.routing.rewriter import catalog_text
from app.rag.routing.summary import (
    answer_summary,
    load_document_texts,
    stream_summary,
    summary_model,
)
from app.rag.routing.summary_cache import Focus, generic_summary, summary_focus
from app.rag.structured.query import (
    NOT_FOUND_MARKER,
    answer_from_dataset,
    answer_from_datasets,
    nested_column_notes,
)
from app.schema.models import (
    Answer,
    CitedPassage,
    DatasetSummary,
    DocumentSummary,
    PlanStep,
    QueryPlan,
    RouteDecision,
    SearchIn,
)
from app.utils.chat import ChatStatus
from app.utils.step_text import fill_question

logger = get_logger(__name__)

ROUTING_FAILED = "Routing failed, so the question uses document search."
NOT_CONFIGURED = "The decision model is not configured, so the question uses document search."
NO_READY_DOCUMENTS = "There are no ready documents to summarize."
NAME_A_DOCUMENT = "Summaries cover one document at a time. Name the document to summarize:"
SUMMARY_NO_TEXT = "No text was found in {filename} to summarize."
SUMMARY_FAILED = "The summary of {filename} failed ({error}). Try again shortly."
TABLE_FAILED = "The query on {table} failed. Try again shortly."
PLAN_FAILED = "Planning the steps for this question failed. Try again shortly."
NAME_A_TABLE = "Name the table this question is about:"
COLUMN_SLUG = re.compile(r"[^a-z0-9]+")
# Progress notes the chat shows while a multistep answer is prepared.
STATUS_PLANNING = "Planning the steps"
STATUS_WRITING = "Writing the answer"
STEP_OUTCOMES = {
    "ok": "done", "not_found": "found nothing", "failed": "failed", "blocked": "skipped",
}


@dataclass(frozen=True)
class RoutedChat:
    """A routed chat answer: the route that produced it and its stream of text.

    The stream may hold ChatStatus progress notes between pieces of text.
    """

    route: str
    deltas: Iterator[str | ChatStatus]


def routed_chat_answer(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, query: str,
    settings: Settings, search: SearchIn | None = None,
) -> RoutedChat | None:
    """Return a routed answer with its route, or None for the document chat path.

    Returns None for the hybrid route (and when broad finds nothing), so the caller uses
    its document path; a failed table answer or plan is streamed as an error, never answered
    from the documents; search.multihop is then set from the router so that path can read more
    graph chunks. For summary and table answers every database read happens before this
    returns. Multistep plans and runs its steps while the response streams, on its own
    connection, sending ChatStatus notes as it goes; a failed plan is raised inside that stream
    as an error. Multistep answers have no passage citations in chat.
    """
    datasets = list_datasets(conn, collection_id)
    documents = ready_documents(conn, collection_id)
    decision = _decide(settings, query, datasets, documents)
    body = SearchIn(query=query, multihop=decision.multihop)
    if search is not None:
        search.multihop = decision.multihop
    if _uses_multistep(decision):
        deltas = _stream_multistep(embedder, collection_id, body, datasets, documents, settings)
        return RoutedChat("multistep", deltas)
    if decision.route == "summary":
        deltas = _stream_summary(conn, settings, collection_id, decision, documents, query)
        return _routed("summary", deltas)
    if decision.route == "broad":
        return _routed("broad", _stream_broad(settings, collection_id, documents, query))
    if decision.route != "sql":
        return None
    try:
        answer = _answer_table(conn, settings, collection_id, query, decision, datasets)
    except HTTPException as error:
        return RoutedChat("sql", _raised(error))
    return RoutedChat("sql", iter([answer.answer]))


def _raised(error: HTTPException) -> Iterator[str]:
    """A stream that raises the error, so the chat sends it as an error event."""
    raise error
    yield ""  # pragma: no cover  (makes this a generator)


def _routed(route: str, deltas: Iterator[str] | None) -> RoutedChat | None:
    """Label a routed stream with its route, or return None when the route gave no stream."""
    return None if deltas is None else RoutedChat(route, deltas)


def answer_routed(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    include_contexts: bool, settings: Settings,
) -> Answer:
    """Route the question and return the answer, labeled with the route that produced it."""
    datasets = list_datasets(conn, collection_id)
    documents = ready_documents(conn, collection_id)
    decision = _decide(settings, body.query, datasets, documents)
    record_query_route(decision.route)
    body = body.model_copy(update={"multihop": decision.multihop})
    answer = _routed_answer(
        conn, embedder, collection_id, body, decision, datasets, documents, settings,
        include_contexts,
    )
    if answer is not None:
        return answer.model_copy(update={"route": decision.route})
    answer = answer_documents(conn, embedder, collection_id, body, include_contexts, settings)
    return answer.model_copy(update={"route": "hybrid"})


def collection_catalog(conn: psycopg.Connection, collection_id: UUID, settings: Settings) -> str:
    """Describe the collection's tables and documents for the question rewrite."""
    datasets = list_datasets(conn, collection_id)
    return catalog_text(settings, datasets, ready_documents(conn, collection_id))


def _uses_multistep(decision: RouteDecision) -> bool:
    """True when the router chose plan-and-execute."""
    return decision.route == "multistep"


def _decide(
    settings: Settings, question: str, datasets: list[DatasetSummary],
    documents: list[DocumentSummary],
) -> RouteDecision:
    """Ask the decision model for the route. Any failure means hybrid document search."""
    if not datasets and not documents:
        return RouteDecision(route="hybrid", reason=NO_TABLES_REASON)
    try:
        client = build_decision_client(settings)
        if client is None:
            logger.warning("router_not_configured")
            return RouteDecision(route="hybrid", reason=NOT_CONFIGURED)
        with timed_stage("route_decision"):
            decision = classify_question(
                client, settings.typesafe_router_model, question, datasets, documents,
                broad=settings.graph_broad_route,
            )
    except Exception:
        logger.exception("route_decision_failed")
        return RouteDecision(route="hybrid", reason=ROUTING_FAILED)
    return decision


def _routed_answer(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    decision: RouteDecision, datasets: list[DatasetSummary], documents: list[DocumentSummary],
    settings: Settings, include_contexts: bool = False,
) -> Answer | None:
    """Answer with the decision's pipeline, or return None when that pipeline does not apply."""
    if _uses_multistep(decision):
        return _answer_multistep(
            conn, embedder, collection_id, body, datasets, documents, settings, include_contexts
        )
    if decision.route == "sql":
        return _answer_table(conn, settings, collection_id, body.query, decision, datasets)
    if decision.route == "summary":
        return _answer_summary(conn, settings, collection_id, decision, documents, body.query)
    if decision.route == "broad":
        return _answer_broad(settings, collection_id, documents, body.query)
    return None


def _answer_broad(
    settings: Settings, collection_id: UUID, documents: list[DocumentSummary], question: str
) -> Answer | None:
    """Answer from the collection's community reports, or None so document search answers.

    None when no community matches, no report answers, or the graph or a model call fails.
    """
    try:
        reports = _broad_reports(settings, collection_id, documents, question)
        text = answer_broad(settings, question, reports) if reports else None
    except Exception:
        logger.exception("broad_answer_failed")
        return None
    if text is None:
        logger.info("broad_no_answer", communities=len(reports))
        return None
    return Answer(answer=text, sources=[], retrieved_contexts=None)


def _stream_broad(
    settings: Settings, collection_id: UUID, documents: list[DocumentSummary], question: str
) -> Iterator[str] | None:
    """Stream the broad answer's combining call, or None so the document chat path answers.

    The community reads and the map calls run before this returns.
    """
    try:
        reports = _broad_reports(settings, collection_id, documents, question)
        return stream_broad(settings, question, reports) if reports else None
    except Exception:
        logger.exception("broad_answer_failed")
        return None


def _broad_reports(
    settings: Settings, collection_id: UUID, documents: list[DocumentSummary], question: str
) -> list[str]:
    """Return the community reports for the question over the collection's ready documents."""
    document_ids = [document.document_id for document in documents]
    return relevant_reports(settings, question, str(collection_id), document_ids)


def _answer_table(
    conn: psycopg.Connection, settings: Settings, collection_id: UUID, question: str,
    decision: RouteDecision, datasets: list[DatasetSummary],
) -> Answer:
    """Answer from the chosen table (the only one when the router named none).

    With several tables and none named, asks the user to name one. Raises a 502 when the query
    fails: document search cannot answer a table question, so there is no fallback.
    """
    table_name = table_for(decision, datasets)
    if table_name is None and len(datasets) == 1:
        table_name = datasets[0].table_name
    if table_name is None:
        return Answer(answer=_table_prompt(datasets), sources=[], retrieved_contexts=None)
    text = _table_text(settings, conn, collection_id, table_name, question)
    if text is None:
        label = _table_label(table_name, datasets)
        raise HTTPException(status_code=502, detail=TABLE_FAILED.format(table=label))
    return Answer(answer=text, sources=[], retrieved_contexts=None)


def _table_prompt(datasets: list[DatasetSummary]) -> str:
    """List the tables so the user can name the one the question is about."""
    lines = [f"{n}. {_dataset_label(d)}" for n, d in enumerate(datasets, start=1)]
    return "\n".join([NAME_A_TABLE, *lines])


def _table_label(table_name: str, datasets: list[DatasetSummary]) -> str:
    """Return the user-facing label of a table (its file and sheet), never the stored name."""
    for dataset in datasets:
        if dataset.table_name == table_name:
            return _dataset_label(dataset)
    return "the table"


def _dataset_label(dataset: DatasetSummary) -> str:
    """Return a table's file name and sheet."""
    return f"{dataset.filename} ({dataset.sheet_name})"


def _answer_summary(
    conn: psycopg.Connection, settings: Settings, collection_id: UUID, decision: RouteDecision,
    documents: list[DocumentSummary], question: str,
) -> Answer | None:
    """Summarize the document the router named, or ask the user to name one.

    Raises a 502 when the summary call fails (no fallback to document search).
    """
    document = document_for(decision, documents)
    if document is None:
        return Answer(answer=_document_prompt(documents), sources=[], retrieved_contexts=None)
    focus = summary_focus(settings, question, document.filename)
    if focus == "off_topic":
        return Answer(answer=OFF_TOPIC_REPLY, sources=[], retrieved_contexts=None)
    texts = _document_texts(settings, document.document_id)
    if not texts:
        text = SUMMARY_NO_TEXT.format(filename=document.filename)
        return Answer(answer=text, sources=[], retrieved_contexts=None)
    try:
        text = _summary_text(conn, settings, document.document_id, question, texts, focus)
    except Exception as error:  # no hybrid fallback: a failed summary is reported as one
        logger.exception("summary_answer_failed")
        detail = SUMMARY_FAILED.format(filename=document.filename, error=type(error).__name__)
        raise HTTPException(status_code=502, detail=detail) from error
    return Answer(answer=f"## {document.filename}\n\n{text}", sources=[], retrieved_contexts=None)


def _summary_text(
    conn: psycopg.Connection, settings: Settings, document_id: str, question: str,
    texts: list[str], focus: Focus,
) -> str:
    """Answer a summary question: the stored generic summary, or tree_summarize for a focus."""
    if focus != "generic":
        return answer_summary(settings, question, texts)
    return generic_summary(
        conn, document_id, texts, summary_model(settings),
        lambda generic: answer_summary(settings, generic, texts),
    )


def _stream_summary(
    conn: psycopg.Connection, settings: Settings, collection_id: UUID, decision: RouteDecision,
    documents: list[DocumentSummary], question: str,
) -> Iterator[str] | None:
    """Stream the summary of the named document: heading, then the summary text.

    A question about another work or topic gets the off-topic reply with no summary call. A
    generic question is answered from the stored summary (written first on a miss) and sent
    as one piece; a focused question streams tree_summarize's last call. A failed summary call
    is streamed as a 502 error (no fallback to document search).
    """
    document = document_for(decision, documents)
    if document is None:
        return iter([_document_prompt(documents)])
    focus = summary_focus(settings, question, document.filename)
    if focus == "off_topic":
        return iter([OFF_TOPIC_REPLY])
    texts = _document_texts(settings, document.document_id)
    if not texts:
        return iter([SUMMARY_NO_TEXT.format(filename=document.filename)])
    try:
        return _summary_deltas(conn, settings, document, question, texts, focus)
    except Exception as error:  # no hybrid fallback: a failed summary is reported as one
        logger.exception("summary_answer_failed")
        detail = SUMMARY_FAILED.format(filename=document.filename, error=type(error).__name__)
        return _raised(HTTPException(status_code=502, detail=detail))


def _summary_deltas(
    conn: psycopg.Connection, settings: Settings, document: DocumentSummary, question: str,
    texts: list[str], focus: Focus,
) -> Iterator[str]:
    """Return the heading and summary text: the stored generic one, or a streamed focused one."""
    heading = f"## {document.filename}\n\n"
    if focus == "generic":
        text = generic_summary(
            conn, document.document_id, texts, summary_model(settings),
            lambda generic: answer_summary(settings, generic, texts),
        )
        return iter([heading, text])
    return _framed(heading, stream_summary(settings, question, texts), "")


def _document_texts(settings: Settings, document_id: str) -> list[str]:
    """Return every chunk text of the document in order ([] when there is none or the read
    fails)."""
    try:
        return load_document_texts(settings, document_id)
    except Exception:
        logger.exception("summary_chunks_failed", document_id=document_id)
        return []


def _framed(head: str, deltas: Iterator[str], tail: str) -> Iterator[str]:
    """Yield the head, every delta, then the tail when there is one."""
    yield head
    yield from deltas
    if tail:
        yield tail


def _document_prompt(documents: list[DocumentSummary]) -> str:
    """List the ready documents so the user can name one to summarize."""
    if not documents:
        return NO_READY_DOCUMENTS
    lines = [f"{number}. {doc.filename}" for number, doc in enumerate(documents, start=1)]
    return "\n".join([NAME_A_DOCUMENT, *lines])


def _table_text(
    settings: Settings, conn: psycopg.Connection, collection_id: UUID, table_name: str,
    question: str,
) -> str | None:
    """Return the table's answer text, or None when the table is absent or the query fails."""
    try:
        result = answer_from_dataset(
            settings=settings,
            llm=build_plan_llm(
                settings, settings.table_sql_thinking_level, settings.table_sql_model,
                settings.table_sql_model_timeout_ms,
            ),
            app_conn=conn,
            collection_id=collection_id,
            table_name=table_name,
            question=question,
        )
    except Exception:
        logger.exception("table_answer_failed", table_name=table_name)
        return None
    return None if result is None else result.answer


def _answer_multistep(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    datasets: list[DatasetSummary], documents: list[DocumentSummary], settings: Settings,
    include_contexts: bool = False,
) -> Answer:
    """Plan the sub-questions, run them, and write one answer from the checked results.

    Raises a 502 when planning fails (no document-search fallback). With include_contexts, the
    passages the document steps retrieved are returned in retrieved_contexts (for evals).
    """
    results = _run_multistep(conn, embedder, collection_id, body, datasets, documents, settings)
    if results is None:
        raise HTTPException(status_code=502, detail=PLAN_FAILED)
    text = synthesize(
        build_plan_llm(
            settings, settings.plan_synthesis_thinking_level, settings.plan_synthesis_model,
            settings.synthesis_timeout_ms,
        ),
        body.query,
        results,
    )
    contexts = _step_contexts(results) if include_contexts else None
    return Answer(answer=text, sources=[], retrieved_contexts=contexts)


def _step_contexts(results: list[StepResult]) -> list[CitedPassage]:
    """Return the passages the steps retrieved, each chunk once, in step order."""
    seen: set[UUID] = set()
    contexts: list[CitedPassage] = []
    for result in results:
        for cited in result.contexts:
            if cited.passage.chunk_id not in seen:
                seen.add(cited.passage.chunk_id)
                contexts.append(cited)
    return contexts


def _stream_multistep(
    embedder: Embedder, collection_id: UUID, body: SearchIn, datasets: list[DatasetSummary],
    documents: list[DocumentSummary], settings: Settings,
) -> Iterator[str | ChatStatus]:
    """Plan, run the steps, and stream the answer, with a status note before each stage.

    Runs while the response streams, so the request's connection is closed: it opens its
    own. When planning fails, it raises a 502 that the chat sends as an error event.
    """
    yield ChatStatus(STATUS_PLANNING)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        plan = _plan(conn, body, datasets, documents, settings)
        if plan is None:
            raise HTTPException(status_code=502, detail=PLAN_FAILED)
        run_step = _step_runner(conn, embedder, collection_id, body, plan, datasets, settings)
        results = yield from _step_events(plan, run_step, settings.plan_max_parallel_steps)
    yield ChatStatus(STATUS_WRITING)
    llm = build_plan_llm(
        settings, settings.plan_synthesis_thinking_level, settings.plan_synthesis_model,
        settings.synthesis_timeout_ms,
    )
    yield from synthesize_stream(llm, body.query, results)


def _step_events(
    plan: QueryPlan, run_step: StepRunner, max_parallel: int
) -> Generator[ChatStatus, None, list[StepResult]]:
    """Run the plan, noting each finished step, and return the results in plan order."""
    finished: dict[int, StepResult] = {}
    for result in iter_plan(plan, run_step, max_parallel):
        finished[result.step.id] = result
        outcome = STEP_OUTCOMES.get(result.status, result.status)
        yield ChatStatus(f"Step {len(finished)} of {len(plan.steps)} {outcome}")
    return [finished[step.id] for step in plan.steps]


def _run_multistep(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    datasets: list[DatasetSummary], documents: list[DocumentSummary], settings: Settings,
) -> list[StepResult] | None:
    """Plan the question and run every step. Return None when planning fails."""
    plan = _plan(conn, body, datasets, documents, settings)
    if plan is None:
        return None
    run_step = _step_runner(conn, embedder, collection_id, body, plan, datasets, settings)
    return run_plan(plan, run_step, settings.plan_max_parallel_steps)


def _plan(
    conn: psycopg.Connection, body: SearchIn, datasets: list[DatasetSummary],
    documents: list[DocumentSummary], settings: Settings,
) -> QueryPlan | None:
    """Return the checked plan for the question, or None when planning fails."""
    try:
        described = _planning_datasets(conn, datasets)
        return plan_question(settings, body.query, described, documents)
    except Exception:
        logger.exception("plan_failed")
        return None


def _step_runner(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    plan: QueryPlan, datasets: list[DatasetSummary], settings: Settings,
) -> StepRunner:
    """Return the function that runs one step on its table or on the documents."""
    feeds = used_as_input(plan)

    def run_step(step: PlanStep, inputs: dict[str, object]) -> StepResult:
        if step.source == "table":
            return _table_step(conn, settings, collection_id, step, inputs, datasets)
        result = _document_step(conn, embedder, collection_id, body, step, inputs, settings)
        if result.status == "ok" and step.id in feeds:
            return _with_extracted_value(settings, result)
        return result

    return run_step


def _planning_datasets(
    conn: psycopg.Connection, datasets: list[DatasetSummary]
) -> list[DatasetSummary]:
    """Add the fields inside list and dict columns to each column name, for the planner.

    orders "items" becomes "items (list of records with fields sku, qty, unit_price)", so the
    planner knows which values a table can match. A failed read keeps the plain columns.
    """
    if not datasets:
        return datasets
    try:
        with timed_stage("plan_columns"):
            notes = {d.table_name: nested_column_notes(conn, d.table_name) for d in datasets}
    except Exception:
        logger.exception("plan_columns_failed")
        return datasets
    noted = []
    for dataset in datasets:
        columns = [_noted(label, notes[dataset.table_name]) for label in dataset.columns]
        noted.append(dataset.model_copy(update={"columns": columns}))
    return noted


def _noted(label: str, notes: dict[str, str]) -> str:
    """Return the column label with its nested-field note, when it has one."""
    note = notes.get(COLUMN_SLUG.sub("_", label.lower()).strip("_"))
    return f"{label} ({note})" if note else label


def _table_step(
    conn: psycopg.Connection, settings: Settings, collection_id: UUID, step: PlanStep,
    inputs: dict[str, object], datasets: list[DatasetSummary],
) -> StepResult:
    """Answer one step from its table, joined with any join_tables.

    Earlier values are bound as $name SQL parameters.
    """
    numbers = [step.table_number, *step.join_tables]
    names = [table_for_number(number, datasets) for number in numbers]
    if any(name is None for name in names):
        return StepResult(step=step, status="failed")
    question = fill_question(step.question, {name: f"${name}" for name in inputs})
    llm = build_plan_llm(
        settings, settings.table_sql_thinking_level, settings.table_sql_model,
        settings.table_sql_model_timeout_ms,
    )
    if step.join_tables:
        aliases = table_aliases(datasets)
        result = answer_from_datasets(
            settings=settings, llm=llm, app_conn=conn, collection_id=collection_id,
            tables=_joined_tables(step, datasets, aliases), question=question, params=dict(inputs),
        )
    else:
        result = answer_from_dataset(
            settings=settings, llm=llm, app_conn=conn, collection_id=collection_id,
            table_name=str(names[0]), question=question, params=dict(inputs),
        )
    if result is None:
        return StepResult(step=step, status="not_found")
    return StepResult(step=step, status="ok", text=result.answer, value=result.value)


def _joined_tables(
    step: PlanStep, datasets: list[DatasetSummary], aliases: list[str]
) -> list[tuple[str, str]]:
    """Return (SQL name, table name) for the step's table and each joined table, main first."""
    numbers = [number for number in [step.table_number, *step.join_tables] if number]
    return [(aliases[number - 1], datasets[number - 1].table_name) for number in numbers]


def _document_step(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    step: PlanStep, inputs: dict[str, object], settings: Settings,
) -> StepResult:
    """Answer one step from the documents. No evidence means not_found, not an answer."""
    values = {name: value_text(value) for name, value in inputs.items()}
    question = fill_question(step.question, values)
    step_body = body.model_copy(update={"query": question})
    answer = answer_documents(conn, embedder, collection_id, step_body, True, settings)
    contexts = tuple(answer.retrieved_contexts or ())
    if not answer.sources or INSUFFICIENT_EVIDENCE in answer.answer:
        return StepResult(step=step, status="not_found", contexts=contexts)
    return StepResult(
        step=step, status="ok", text=answer.answer, value=answer.answer, contexts=contexts
    )


def _with_extracted_value(settings: Settings, result: StepResult) -> StepResult:
    """Cut a document answer down to the short value a later step needs."""
    prompt = EXTRACT_VALUE_PROMPT.format(
        output=result.step.output or "answer", question=user_question(result.step.question),
        answer=result.text,
    )
    with timed_stage("plan_extract"), llm_stage("value_extract"):
        llm = build_plan_llm(settings, settings.plan_synthesis_thinking_level)
        value = str(llm.complete(prompt).text).strip()
    if not value or NOT_FOUND_MARKER in value:
        return StepResult(step=result.step, status="not_found", text=result.text)
    return StepResult(step=result.step, status="ok", text=result.text, value=value)


def answer_documents(
    conn: psycopg.Connection, embedder: Embedder, collection_id: UUID, body: SearchIn,
    include_contexts: bool, settings: Settings,
) -> Answer:
    """Answer from the document passages: search, rerank, then a cited answer."""
    candidates = body.model_copy(update={"top_k": settings.rerank_candidates})
    passages = search_passages(conn, collection_id, candidates, embedder, settings)
    if not passages:
        return Answer(
            answer=INSUFFICIENT_EVIDENCE, sources=[],
            retrieved_contexts=[] if include_contexts else None,
        )
    sources = rerank_sources(passages, body.query, settings.answer_top_k, settings)
    with timed_stage("generation"):
        generated = generate_answer(conn, collection_id, body.query, sources, settings)
    return answer_from_generated(generated, sources, include_contexts)
