"""Classify a question with one small structured Gemini call.

The router picks one of four routes: documents, table, parallel, or multistep. Parallel and
multistep come with ordered sub-questions, each with its own source. Any error or invalid
answer falls back to document search, so routing never fails a turn.
Dataset table names are internal IDs, so the model sees numbered datasets and answers with a number.
"""

from typing import Any

from app.observability import get_logger
from app.schema.models import DatasetSummary, RouteDecision, SubQuestion

logger = get_logger(__name__)

FALLBACK_REASON = "Routing was unavailable, so the question uses document search."
NO_TABLES_REASON = "The collection has no tables, so the question uses document search."
MAX_SUB_QUESTIONS = 4

ROUTER_PROMPT = """Decide how to answer the user's question about a collection of files.

Choose one route:
- documents: the answer comes from the text of the files (reports, notes, PDFs, and similar).
- table: the answer is a computation over one table (totals, averages, counts, filters, rankings).
  Several numbers from the same table, such as a total and a filtered count, are still one
  table question.
- parallel: the question has two or more parts that use different sources or unrelated facts,
  and no part needs the answer to another part.
- multistep: the question has two or more parts, and a later part needs the answer to an
  earlier part.

For parallel and multistep, list the parts as sub-questions in order. Each sub-question has a
source: documents, or table with the number of the table it needs.

Tables available:
{tables}

Reply with the route, the table number for a table route, the sub-questions for a parallel or
multistep route, and a short reason.

Question: {question}
"""


def classify_question(llm: Any, question: str, datasets: list[DatasetSummary]) -> RouteDecision:
    """Return the route for a question. Failures and invalid answers become document search."""
    if not datasets:
        return RouteDecision(route="documents", reason=NO_TABLES_REASON)
    try:
        raw = _ask_model(llm, question, datasets)
    except Exception:
        logger.exception("route_classifier_failed")
        return RouteDecision(route="documents", reason=FALLBACK_REASON)
    decision = _validated(raw, datasets)
    logger.info(
        "question_routed",
        question=question,
        route=decision.route,
        dataset_number=decision.dataset_number,
        sub_question_count=len(decision.sub_questions),
        reason=decision.reason,
    )
    return decision


def table_for(decision: RouteDecision, datasets: list[DatasetSummary]) -> str | None:
    """Return the table name the decision points at, or None for a documents route."""
    return table_for_number(decision.dataset_number, datasets)


def table_for_number(number: int | None, datasets: list[DatasetSummary]) -> str | None:
    """Map a 1-based dataset number to its internal table name, or None when it is unknown."""
    if number is None or not 1 <= number <= len(datasets):
        return None
    return datasets[number - 1].table_name


def _ask_model(llm: Any, question: str, datasets: list[DatasetSummary]) -> Any:
    """Call the model with a structured output schema and return the parsed object."""
    structured = llm.as_structured_llm(RouteDecision)
    response = structured.complete(_prompt(question, datasets))
    return response.raw


def _prompt(question: str, datasets: list[DatasetSummary]) -> str:
    """Build the routing prompt with the numbered dataset list."""
    return ROUTER_PROMPT.format(tables=_table_lines(datasets), question=question)


def _table_lines(datasets: list[DatasetSummary]) -> str:
    """List each dataset with its number, file, sheet, and column names."""
    return "\n".join(
        f"{number}. file: {d.filename}, sheet: {d.sheet_name}, columns: {', '.join(d.columns)}"
        for number, d in enumerate(datasets, start=1)
    )


def _validated(raw: Any, datasets: list[DatasetSummary]) -> RouteDecision:
    """Check the model's answer against the dataset list. Anything odd becomes documents."""
    if not isinstance(raw, RouteDecision):
        return RouteDecision(route="documents", reason=FALLBACK_REASON)
    if raw.route == "documents":
        return RouteDecision(route="documents", reason=raw.reason)
    if raw.route == "table":
        return _validated_table(raw, datasets)
    return _validated_composed(raw, datasets)


def _validated_table(raw: RouteDecision, datasets: list[DatasetSummary]) -> RouteDecision:
    """Keep a table route only when its number names a dataset."""
    if table_for_number(raw.dataset_number, datasets) is None:
        return RouteDecision(route="documents", reason=FALLBACK_REASON)
    return RouteDecision(route="table", dataset_number=raw.dataset_number, reason=raw.reason)


def _validated_composed(raw: RouteDecision, datasets: list[DatasetSummary]) -> RouteDecision:
    """Clean the sub-questions. One usable part becomes a single route; none becomes documents."""
    parts = [_checked_part(part, datasets) for part in raw.sub_questions[:MAX_SUB_QUESTIONS]]
    parts = [part for part in parts if part.text.strip()]
    if not parts:
        return RouteDecision(route="documents", reason=FALLBACK_REASON)
    if len(parts) == 1:
        return _single_part_route(parts[0], raw.reason)
    return RouteDecision(route=raw.route, sub_questions=parts, reason=raw.reason)


def _checked_part(part: SubQuestion, datasets: list[DatasetSummary]) -> SubQuestion:
    """Send a table part with an unknown number to document search."""
    if part.source == "table" and table_for_number(part.dataset_number, datasets) is None:
        return SubQuestion(text=part.text, source="documents")
    return part


def _single_part_route(part: SubQuestion, reason: str) -> RouteDecision:
    """A composed question with one part is answered as that part alone."""
    if part.source == "table":
        return RouteDecision(route="table", dataset_number=part.dataset_number, reason=reason)
    return RouteDecision(route="documents", reason=reason)
