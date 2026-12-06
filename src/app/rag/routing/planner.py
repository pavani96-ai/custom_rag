"""Plan a multi-part question: one model call splits it into sub-questions with dependencies.

The plan names a source for each step (a numbered table or the documents), the earlier steps it
needs, and the values it takes from them. The plan is checked in code before anything runs, so a
bad plan is rejected instead of producing a chain of wrong answers.
"""

import re

from llama_index.core import PromptTemplate
from pydantic import ValidationError

from app.config.settings import Settings
from app.guardrails.untrusted import QUESTION_RULE, user_question
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.providers.llm import build_plan_llm, json_chat
from app.schema.models import DatasetSummary, DocumentSummary, PlanStep, QueryPlan

logger = get_logger(__name__)

PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
# "in table 2", "(of Table 1)": the plan's table numbers mean nothing to the SQL writer, which
# sees its table as t and answers NOT_FOUND for a table it cannot see.
TABLE_NUMBER_PHRASE = re.compile(
    r"\s*\(?\b(?:in|of|from|for|within)\s+(?:the\s+)?table\s*#?\d+\b\)?", re.IGNORECASE
)
RESERVED_NAMES = {"df", "pd", "np"}
PLAN_PROMPT = (
    "Split the user question into the fewest sub-questions that answer it, at most "
    "{max_steps}. Each step uses one source: a numbered table (source table, with its "
    "table_number) or the documents (source documents). Use a table only when its columns "
    "hold the needed values. Columns in parentheses hold lists or records; their fields are "
    "listed and can be queried. When one table does not hold every column a table step needs "
    "(for example orders hold SKUs but the category is in another table), keep it one step "
    "and list the other tables in join_tables; the step can join them on a shared column.\n"
    "Steps that do not need each other's results have no depends_on, so they can run at the "
    "same time. When a step needs a value found by an earlier step, list that step in "
    "depends_on and in inputs, and write the value in the question as a placeholder in curly "
    "braces, for example: 'Which medications does the patient with ID {{patient_id}} take?' "
    "with inputs [{{name: patient_id, step: 1}}]. Never guess or write that value yourself. "
    "Placeholder names are lowercase letters, digits, and underscores. Set output to a short "
    "name of the one value each step produces, and ask the step for that one value, not a "
    "whole record. When a later table step filters on that value, ask for it as the table "
    "stores it: an ID, SKU, or code from that table's columns rather than a name or title. "
    "Documents steps only look up text in the documents; they cannot calculate or check the "
    "data. A question about the quality of table data (missing values, duplicates, impossible "
    "values) is a table step on that table that names the checks and columns, for example "
    "'How many rows have a missing order_id or revenue, how many order_id values repeat, and "
    "how many rows have a negative quantity or revenue?'. Ask a table step for a calculated "
    "value (a percent change, ratio, share, or difference) so the query computes it, for example "
    "'What share of total revenue comes from customer_segment {{segment}}?', and never add "
    "a step that only calculates from earlier results. Never write a table number or file "
    "name in a step question; table_number already says which table it uses. A "
    "question with one part is one step.\n\n"
    f"{QUESTION_RULE}\n\nTables:\n{{tables}}\n\nDocuments:\n{{documents}}\n\n"
    "User question: {question}\n"
)




class PlanError(ValueError):
    """The plan cannot be used. The message says why."""


def parse_plan(text: str) -> QueryPlan:
    """Read the model's JSON plan. Raises PlanError when it is not a valid plan."""
    try:
        return QueryPlan.model_validate_json(text)
    except ValidationError as caught:
        count = caught.error_count()
        raise PlanError(f"the plan does not match the plan schema ({count} errors)") from caught


def plan_question(
    settings: Settings,
    question: str,
    datasets: list[DatasetSummary],
    documents: list[DocumentSummary],
) -> QueryPlan:
    """Ask the model for a plan and return it once it passes the checks. Raises PlanError."""
    llm = build_plan_llm(settings, settings.plan_thinking_level, settings.planner_model)
    prompt = PromptTemplate(PLAN_PROMPT).format(
        max_steps=str(settings.plan_max_steps),
        tables=_table_lines(datasets),
        documents=_document_lines(documents),
        question=user_question(question),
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


def strip_table_numbers(question: str) -> str:
    """Return the question without phrases that point at a plan table number."""
    return TABLE_NUMBER_PHRASE.sub("", question).strip()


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
        if not _usable_name(name)
    )
    placeholders = set(PLACEHOLDER.findall(step.question))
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


def _usable_name(name: str) -> bool:
    """True for a plain lowercase identifier that does not hide a sandbox name."""
    return (
        name.isidentifier()
        and not name.startswith("_")
        and name == name.lower()
        and name not in RESERVED_NAMES
    )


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
    """List the documents by file name."""
    if not documents:
        return "(none)"
    return "\n".join(f"- {document.filename}" for document in documents)
