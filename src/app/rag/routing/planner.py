"""Plan a multi-part question: one model call splits it into sub-questions with dependencies.

The plan names a source for each step (a numbered table or the documents), the earlier steps it
needs, and the values it takes from them. The plan is checked in code before anything runs, so a
bad plan is rejected instead of producing a chain of wrong answers.
"""

from llama_index.core import PromptTemplate
from pydantic import ValidationError

from app.config.settings import Settings
from app.exception_handling.exceptions import PlanError
from app.guardrails.untrusted import user_question
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import PLAN_PROMPT
from app.rag.providers.llm import build_plan_llm, json_chat
from app.rag.structured.parse import is_table_file
from app.schema.models import DatasetSummary, DocumentSummary, PlanStep, QueryPlan
from app.utils.step_text import placeholder_names, strip_table_numbers

logger = get_logger(__name__)


def parse_plan(text: str) -> QueryPlan:
    """Read the model's JSON plan. Raises PlanError when it is not a valid plan."""
    try:
        return QueryPlan.model_validate_json(text)
    except ValidationError as caught:
        count = caught.error_count()
        raise PlanError(f"the plan does not match the plan schema ({count} errors)") from caught


def plan_question(
    settings: Settings, question: str, datasets: list[DatasetSummary],
    documents: list[DocumentSummary],
) -> QueryPlan:
    """Ask the model for a plan and return it once it passes the checks. Raises PlanError."""
    llm = build_plan_llm(settings, settings.plan_thinking_level, settings.planner_model)
    prompt = PromptTemplate(PLAN_PROMPT).format(
        max_steps=str(settings.plan_max_steps), tables=_table_lines(datasets),
        documents=_document_lines(documents), question=user_question(question),
    )
    with timed_stage("plan"), llm_stage("planner"):
        reply = json_chat(llm, prompt, QueryPlan)
    plan = parse_plan(reply)
    problems = plan_problems(plan, len(datasets), settings.plan_max_steps)
    if problems:
        logger.warning("plan_invalid", question=question, problems=problems)
        raise PlanError("; ".join(problems))
    plan = without_table_numbers(plan)
    logger.info("plan_ready", question=question, steps=[step.model_dump() for step in plan.steps])
    return plan


def without_table_numbers(plan: QueryPlan) -> QueryPlan:
    """Remove "in table 2"-style phrases from table steps; the step already names its table."""
    steps = [
        step.model_copy(update={"question": strip_table_numbers(step.question)})
        if step.source == "table"
        else step
        for step in plan.steps
    ]
    return plan.model_copy(update={"steps": steps})


def plan_problems(plan: QueryPlan, table_count: int, max_steps: int) -> list[str]:
    """Return every reason the plan cannot run. An empty list means the plan is valid."""
    if not 1 <= len(plan.steps) <= max_steps:
        return [f"plan has {len(plan.steps)} steps; allowed 1 to {max_steps}"]
    problems: list[str] = []
    for position, step in enumerate(plan.steps, start=1):
        if step.id != position:
            problems.append(f"step {position} has id {step.id}; ids must be 1, 2, 3 in order")
        problems.extend(_step_problems(step, table_count))
    return problems


def dependencies(step: PlanStep) -> set[int]:
    """Return the IDs of the steps this step waits for: depends_on plus its inputs."""
    return set(step.depends_on) | {item.step for item in step.inputs}


def _step_problems(step: PlanStep, table_count: int) -> list[str]:
    """Check one step's dependencies, placeholders, and table number."""
    problems = [
        f"step {step.id} depends on step {other}, which does not run before it"
        for other in sorted(dependencies(step))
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


def _join_problems(step: PlanStep, table_count: int) -> list[str]:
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


def _table_lines(datasets: list[DatasetSummary]) -> str:
    """Describe each numbered table by file, sheet, and columns."""
    if not datasets:
        return "(none)"
    return "\n".join(
        f"{number}. file: {d.filename}, sheet: {d.sheet_name}, columns: {', '.join(d.columns)}"
        for number, d in enumerate(datasets, start=1)
    )


def _document_lines(documents: list[DocumentSummary]) -> str:
    """List the text documents by file name. Table files are left out: they are stored only as
    tables (no chunks), so a documents step about one would find nothing."""
    texts = [d for d in documents if not is_table_file(d.filename)]
    if not texts:
        return "(none)"
    return "\n".join(f"- {document.filename}" for document in texts)
