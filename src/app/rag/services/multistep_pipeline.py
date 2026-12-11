"""Plan a multi-part question: one model call splits it into sub-questions with dependencies.

The plan names a source for each step (a numbered table or the documents), the earlier steps it
needs, and the values it takes from them. The plan is checked in code before anything runs, so a
bad plan is rejected instead of producing a chain of wrong answers.
"""

import re
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import UUID

from fastapi import HTTPException
from llama_index.core import PromptTemplate
from llama_index.core.llms import LLM
from pydantic import ValidationError

from app.config.settings import Settings
from app.db.database import AsyncDb, connect_async_db
from app.exception_handling.exceptions import PlanError
from app.guardrails.untrusted import user_question
from app.observability.logs import get_logger
from app.observability.metrics import astream_text, llm_stage
from app.observability.tracing import timed_stage
from app.rag.orchestration import multistep_graph
from app.rag.prompts import prompts
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import ajson_chat, build_plan_llm
from app.rag.routing.classifier import table_for_number
from app.rag.services.hybrid_pipeline import answer_documents
from app.rag.services.sql_pipeline import joined_tables
from app.rag.structured import table_query
from app.rag.structured.table_ingest import is_table_file
from app.schema import models
from app.utils.chat_stream import ChatStatus

logger = get_logger(__name__)


def parse_plan(text: str) -> models.QueryPlan:
    """Read the model's JSON plan. Raises PlanError when it is not a valid plan."""
    try:
        return models.QueryPlan.model_validate_json(text)
    except ValidationError as caught:
        count = caught.error_count()
        raise PlanError(f"the plan does not match the plan schema ({count} errors)") from caught


async def plan_question(
    settings: Settings, question: str, datasets: list[models.DatasetSummary],
    documents: list[models.DocumentSummary],
) -> models.QueryPlan:
    """Ask the model for a plan and return it once it passes the checks. Raises PlanError."""
    llm = build_plan_llm(settings, settings.plan_thinking_level, settings.planner_model)
    prompt = PromptTemplate(prompts.PLAN_PROMPT).format(
        max_steps=str(settings.plan_max_steps), tables=_table_lines(datasets),
        documents=_document_lines(documents), question=user_question(question),
    )
    with timed_stage("plan"), llm_stage("planner"):
        reply = await ajson_chat(llm, prompt, models.QueryPlan)
    plan = parse_plan(reply)
    problems = plan_problems(plan, len(datasets), settings.plan_max_steps)
    if problems:
        logger.warning("plan_invalid", question=question, problems=problems)
        raise PlanError("; ".join(problems))
    plan = without_table_numbers(plan)
    logger.info("plan_ready", question=question, steps=[step.model_dump() for step in plan.steps])
    return plan


def without_table_numbers(plan: models.QueryPlan) -> models.QueryPlan:
    """Remove "in table 2"-style phrases from table steps; the step already names its table."""
    steps = [
        step.model_copy(update={"question": strip_table_numbers(step.question)})
        if step.source == "table"
        else step
        for step in plan.steps
    ]
    return plan.model_copy(update={"steps": steps})


def plan_problems(plan: models.QueryPlan, table_count: int, max_steps: int) -> list[str]:
    """Return every reason the plan cannot run. An empty list means the plan is valid."""
    if not 1 <= len(plan.steps) <= max_steps:
        return [f"plan has {len(plan.steps)} steps; allowed 1 to {max_steps}"]
    problems: list[str] = []
    for position, step in enumerate(plan.steps, start=1):
        if step.id != position:
            problems.append(f"step {position} has id {step.id}; ids must be 1, 2, 3 in order")
        problems.extend(_step_problems(step, table_count))
    return problems


def _step_problems(step: models.PlanStep, table_count: int) -> list[str]:
    """Check one step's dependencies, placeholders, and table number."""
    problems = [
        f"step {step.id} depends on step {other}, which does not run before it"
        for other in sorted(multistep_graph.dependencies(step))
        if not 1 <= other < step.id
    ]
    names = [item.name for item in step.inputs]
    if len(set(names)) != len(names):
        problems.append(f"step {step.id} repeats an input name")
    problems.extend(
        f"step {step.id} input name {name!r} is not allowed"
        for name in names
        if not (name.isidentifier() and not name.startswith("_") and name == name.lower())
    )
    placeholders = placeholder_names(step.question)
    if placeholders != set(names):
        problems.append(
            f"step {step.id} placeholders {sorted(placeholders)} do not match inputs {names}"
        )
    if step.source == "table" and not _valid_table(step.table_number, table_count):
        problems.append(f"step {step.id} names table {step.table_number}, which does not exist")
    problems.extend(_join_problems(step, table_count))
    return problems


def _join_problems(step: models.PlanStep, table_count: int) -> list[str]:
    """Check that joined tables exist, belong to a table step, and are not repeated."""
    if not step.join_tables:
        return []
    if step.source != "table":
        return [f"step {step.id} joins tables but uses the documents"]
    problems = [
        f"step {step.id} joins table {number}, which does not exist"
        for number in step.join_tables
        if not _valid_table(number, table_count)
    ]
    numbers = [step.table_number, *step.join_tables]
    if len(set(numbers)) != len(numbers):
        problems.append(f"step {step.id} repeats a table")
    return problems


def _valid_table(number: int | None, table_count: int) -> bool:
    """True when the table number points at one of the collection's tables."""
    return number is not None and 1 <= number <= table_count


def _table_lines(datasets: list[models.DatasetSummary]) -> str:
    """Describe each numbered table by file, sheet, and columns."""
    if not datasets:
        return "(none)"
    return "\n".join(
        f"{number}. file: {d.filename}, sheet: {d.sheet_name}, columns: {', '.join(d.columns)}"
        for number, d in enumerate(datasets, start=1)
    )


def _document_lines(documents: list[models.DocumentSummary]) -> str:
    """List the text documents by file name. Table files are left out: they are stored only as
    tables (no chunks), so a documents step about one would find nothing."""
    texts = [d for d in documents if not is_table_file(d.filename)]
    if not texts:
        return "(none)"
    return "\n".join(f"- {document.filename}" for document in texts)


# Step question text: {name} placeholders and plan table-number phrases.

PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
# "in table 2", "(of Table 1)": the plan's table numbers mean nothing to the SQL writer, which
# sees its table as t and answers NOT_FOUND for a table it cannot see.
TABLE_NUMBER_PHRASE = re.compile(
    r"\s*\(?\b(?:in|of|from|for|within)\s+(?:the\s+)?table\s*#?\d+\b\)?", re.IGNORECASE
)


def placeholder_names(question: str) -> set[str]:
    """Return the names of the {name} placeholders in a step question."""
    return set(PLACEHOLDER.findall(question))


def fill_question(question: str, values: dict[str, str]) -> str:
    """Replace each {name} placeholder with its text; unknown names stay as they are."""
    return PLACEHOLDER.sub(lambda match: values.get(match.group(1), match.group(0)), question)


def strip_table_numbers(question: str) -> str:
    """Return the question without phrases that point at a plan table number."""
    return TABLE_NUMBER_PHRASE.sub("", question).strip()


async def run_plan(
    plan: models.QueryPlan, run_step: multistep_graph.StepRunner, max_parallel: int
) -> list[multistep_graph.StepResult]:
    """Run every step once in dependency order and return the results in plan order.

    max_parallel caps how many independent steps run at the same time (PLAN_MAX_PARALLEL_STEPS).
    """
    results = {
        result.step.id: result async for result in iter_plan(plan, run_step, max_parallel)
    }
    return multistep_graph.in_plan_order(plan, results)


async def iter_plan(
    plan: models.QueryPlan, run_step: multistep_graph.StepRunner, max_parallel: int
) -> AsyncIterator[multistep_graph.StepResult]:
    """Run every step once in dependency order, yielding each result as soon as it is known.

    Steps of one wave run at the same time; their results arrive in the order they finish.
    Steps that can never run (their dependencies failed or never ran) are yielded as blocked.
    The steps run on the execution graph (rag/orchestration/multistep_graph.py).
    """
    state = multistep_graph.PlanState(plan=plan, results={})
    run = multistep_graph.PlanRun(runner_for=lambda _plan: run_step)
    async for event in multistep_graph.plan_events(
        multistep_graph.EXECUTION_GRAPH, state, run, max_parallel
    ):
        if "result" in event:
            yield event["result"]


def used_as_input(plan: models.QueryPlan) -> set[int]:
    """Return the IDs of steps whose value a later step takes as an input."""
    return {item.step for step in plan.steps for item in step.inputs}


def value_text(value: Any) -> str:
    """Write a step value as plain text for a document question: fields as `name: value`."""
    if isinstance(value, dict):
        return "; ".join(f"{key}: {value_text(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(value_text(item) for item in value)
    return str(value)


async def synthesize_stream(
    llm: LLM, question: str, results: list[multistep_graph.StepResult]
) -> AsyncIterator[str]:
    """Stream the final answer from the step results, with the same rules as synthesize.

    No usable result or a one-step plan yields one piece of text with no model call.
    """
    usable = [result for result in results if result.status == "ok"]
    if not usable:
        yield prompts.INSUFFICIENT_EVIDENCE
        return
    if len(results) == 1:
        yield usable[0].text
        return
    prompt = prompts.SYNTHESIS_PROMPT.format(
        question=user_question(question), results=_results_text(results)
    )
    async for piece in astream_text(llm, prompt, "plan_synthesis"):
        yield piece


async def synthesize(llm: LLM, question: str, results: list[multistep_graph.StepResult]) -> str:
    """Write the final answer from the step results. No usable result means no evidence.

    A one-step plan returns that step's answer as-is, with no model call.
    """
    usable = [result for result in results if result.status == "ok"]
    if not usable:
        return prompts.INSUFFICIENT_EVIDENCE
    if len(results) == 1:
        return usable[0].text
    prompt = prompts.SYNTHESIS_PROMPT.format(
        question=user_question(question), results=_results_text(results)
    )
    with timed_stage("plan_synthesis"), llm_stage("plan_synthesis"):
        return str((await llm.acomplete(prompt)).text).strip()


def _results_text(results: list[multistep_graph.StepResult]) -> str:
    """List each step's question, status, and answer for the synthesis prompt."""
    lines = []
    for result in results:
        answer = result.text if result.status == "ok" else "(no answer)"
        lines.append(f"{result.step.id}. [{result.status}] {result.step.question}\n   {answer}")
    return "\n".join(lines)


PLAN_FAILED = "Planning the steps for this question failed. Try again shortly."


COLUMN_SLUG = re.compile(r"[^a-z0-9]+")


# Progress notes the chat shows while a multistep answer is prepared.
STATUS_PLANNING = "Planning the steps"


STATUS_WRITING = "Writing the answer"


STEP_OUTCOMES = {
    "ok": "done", "not_found": "found nothing", "failed": "failed", "blocked": "skipped",
}


async def answer_multistep(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, body: models.SearchIn,
    datasets: list[models.DatasetSummary], documents: list[models.DocumentSummary],
    settings: Settings,
    include_contexts: bool = False,
) -> models.Answer:
    """Plan the sub-questions, run them, and write one answer from the checked results.

    Runs the multistep graph (rag/orchestration/multistep_graph.py). Raises a 502 when planning
    fails (no document-search fallback). With include_contexts, the passages the document steps
    retrieved are returned in retrieved_contexts (for evals).
    """

    async def write_answer(results: list[multistep_graph.StepResult]) -> AsyncIterator[str]:
        """Write the whole answer in one piece."""
        yield await synthesize(_synthesis_llm(settings), body.query, results)

    run = _plan_run(db, embedder, collection_id, body, datasets, documents, settings, write_answer)
    final = await multistep_graph.run_graph(
        multistep_graph.MULTISTEP_GRAPH, multistep_graph.PlanState(results={}), run,
        settings.plan_max_parallel_steps
    )
    results = multistep_graph.in_plan_order(final["plan"], final["results"])
    contexts = _step_contexts(results) if include_contexts else None
    return models.Answer(answer=final["answer"], sources=[], retrieved_contexts=contexts)


def _step_contexts(results: list[multistep_graph.StepResult]) -> list[models.CitedPassage]:
    """Return the passages the steps retrieved, each chunk once, in step order."""
    seen: set[UUID] = set()
    contexts: list[models.CitedPassage] = []
    for result in results:
        for cited in result.contexts:
            if cited.passage.chunk_id not in seen:
                seen.add(cited.passage.chunk_id)
                contexts.append(cited)
    return contexts


async def stream_multistep(
    embedder: Embedder, collection_id: UUID, body: models.SearchIn,
    datasets: list[models.DatasetSummary],
    documents: list[models.DocumentSummary], settings: Settings,
) -> AsyncIterator[str | ChatStatus]:
    """Plan, run the steps, and stream the answer, with a status note before each stage.

    Runs the multistep graph while the response streams, so the request's connection is closed:
    it opens its own. When planning fails, it raises a 502 that the chat sends as an error event.
    """
    yield ChatStatus(STATUS_PLANNING)

    def write_answer(results: list[multistep_graph.StepResult]) -> AsyncIterator[str]:
        """Stream the answer piece by piece."""
        return synthesize_stream(_synthesis_llm(settings), body.query, results)

    async with connect_async_db(settings.database_url) as db:
        run = _plan_run(
            db, embedder, collection_id, body, datasets, documents, settings, write_answer
        )
        events = multistep_graph.plan_events(
            multistep_graph.MULTISTEP_GRAPH, multistep_graph.PlanState(results={}), run,
            settings.plan_max_parallel_steps
        )
        async for piece in chat_pieces(events):
            yield piece


async def chat_pieces(
    events: AsyncIterator[dict[str, Any]]
) -> AsyncIterator[str | ChatStatus]:
    """Turn the graph's events into chat status notes and answer text."""
    total, finished = 0, 0
    async for event in events:
        if "planned" in event:
            total = event["planned"]
        elif "result" in event:
            finished += 1
            outcome = STEP_OUTCOMES.get(event["result"].status, event["result"].status)
            yield ChatStatus(f"Step {finished} of {total} {outcome}")
        elif "stage" in event:
            yield ChatStatus(STATUS_WRITING)
        elif "answer" in event:
            yield event["answer"]


def _synthesis_llm(settings: Settings) -> LLM:
    """Build the model that writes the final answer."""
    return build_plan_llm(
        settings, settings.plan_synthesis_thinking_level, settings.plan_synthesis_model,
        settings.synthesis_timeout_ms,
    )


def _plan_run(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, body: models.SearchIn,
    datasets: list[models.DatasetSummary], documents: list[models.DocumentSummary],
    settings: Settings,
    write_answer: Callable[[list[multistep_graph.StepResult]], AsyncIterator[str]],
) -> multistep_graph.PlanRun:
    """Return what the multistep graph's nodes call: planner, step runner, answer writer."""

    async def make_plan() -> models.QueryPlan:
        """Return the checked plan, or raise a 502 when planning fails."""
        plan = await _plan(db, body, datasets, documents, settings)
        if plan is None:
            raise HTTPException(status_code=502, detail=PLAN_FAILED)
        return plan

    runners: dict[int, multistep_graph.StepRunner] = {}

    def runner_for(plan: models.QueryPlan) -> multistep_graph.StepRunner:
        """Return the step runner for the plan, built once per plan."""
        if id(plan) not in runners:
            runners[id(plan)] = _step_runner(
                db, embedder, collection_id, body, plan, datasets, settings
            )
        return runners[id(plan)]

    return multistep_graph.PlanRun(
        runner_for=runner_for, make_plan=make_plan, write_answer=write_answer
    )


async def _plan(
    db: AsyncDb, body: models.SearchIn, datasets: list[models.DatasetSummary],
    documents: list[models.DocumentSummary], settings: Settings,
) -> models.QueryPlan | None:
    """Return the checked plan for the question, or None when planning fails."""
    try:
        described = await _planning_datasets(db, datasets)
        return await plan_question(settings, body.query, described, documents)
    except Exception:
        logger.exception("plan_failed")
        return None


def _step_runner(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, body: models.SearchIn,
    plan: models.QueryPlan, datasets: list[models.DatasetSummary], settings: Settings,
) -> multistep_graph.StepRunner:
    """Return the function that runs one step on its table or on the documents."""
    feeds = used_as_input(plan)

    async def run_step(
        step: models.PlanStep, inputs: dict[str, object]
    ) -> multistep_graph.StepResult:
        """Run one plan step with the values of the steps it depends on."""
        if step.source == "table":
            return await _table_step(db, settings, collection_id, step, inputs, datasets)
        result = await _document_step(db, embedder, collection_id, body, step, inputs, settings)
        if result.status == "ok" and step.id in feeds:
            return await _with_extracted_value(settings, result)
        return result

    return run_step


async def _planning_datasets(
    db: AsyncDb, datasets: list[models.DatasetSummary]
) -> list[models.DatasetSummary]:
    """Add the fields inside list and dict columns to each column name, for the planner.

    orders "items" becomes "items (list of records with fields sku, qty, unit_price)", so the
    planner knows which values a table can match. A failed read keeps the plain columns.
    """
    if not datasets:
        return datasets
    try:
        with timed_stage("plan_columns"):
            notes = {
                d.table_name: await table_query.nested_column_notes(db, d.table_name)
                for d in datasets
            }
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


async def _table_step(
    db: AsyncDb, settings: Settings, collection_id: UUID, step: models.PlanStep,
    inputs: dict[str, object], datasets: list[models.DatasetSummary],
) -> multistep_graph.StepResult:
    """Answer one step from its table, joined with any join_tables.

    Earlier values are bound as $name SQL parameters.
    """
    numbers = [step.table_number, *step.join_tables]
    names = [table_for_number(number, datasets) for number in numbers]
    if any(name is None for name in names):
        return multistep_graph.StepResult(step=step, status="failed")
    question = fill_question(step.question, {name: f"${name}" for name in inputs})
    llm = build_plan_llm(
        settings, settings.table_sql_thinking_level, settings.table_sql_model,
        settings.table_sql_model_timeout_ms,
    )
    if step.join_tables:
        result = await table_query.answer_from_datasets(
            settings=settings, llm=llm, app_db=db, collection_id=collection_id,
            tables=joined_tables(numbers, datasets), question=question, params=dict(inputs),
        )
    else:
        result = await table_query.answer_from_dataset(
            settings=settings, llm=llm, app_db=db, collection_id=collection_id,
            table_name=str(names[0]), question=question, params=dict(inputs),
        )
    if result is None:
        return multistep_graph.StepResult(step=step, status="not_found")
    return multistep_graph.StepResult(
        step=step, status="ok", text=result.answer, value=result.value
    )


async def _document_step(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, body: models.SearchIn,
    step: models.PlanStep, inputs: dict[str, object], settings: Settings,
) -> multistep_graph.StepResult:
    """Answer one step from the documents. No evidence means not_found, not an answer."""
    values = {name: value_text(value) for name, value in inputs.items()}
    question = fill_question(step.question, values)
    step_body = body.model_copy(update={"query": question})
    answer = await answer_documents(
        db, embedder, collection_id, step_body, True, settings, split=False
    )
    contexts = tuple(answer.retrieved_contexts or ())
    if not answer.sources or prompts.INSUFFICIENT_EVIDENCE in answer.answer:
        return multistep_graph.StepResult(step=step, status="not_found", contexts=contexts)
    return multistep_graph.StepResult(
        step=step, status="ok", text=answer.answer, value=answer.answer, contexts=contexts
    )


async def _with_extracted_value(
    settings: Settings, result: multistep_graph.StepResult
) -> multistep_graph.StepResult:
    """Cut a document answer down to the short value a later step needs."""
    prompt = prompts.EXTRACT_VALUE_PROMPT.format(
        output=result.step.output or "answer", question=user_question(result.step.question),
        answer=result.text,
    )
    with timed_stage("plan_extract"), llm_stage("value_extract"):
        llm = build_plan_llm(settings, settings.plan_synthesis_thinking_level)
        value = str((await llm.acomplete(prompt)).text).strip()
    if not value or prompts.NOT_FOUND_MARKER in value:
        return multistep_graph.StepResult(step=result.step, status="not_found", text=result.text)
    return multistep_graph.StepResult(step=result.step, status="ok", text=result.text, value=value)
