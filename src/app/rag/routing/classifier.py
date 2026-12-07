"""Pick a route for a question with the TypeSafe AI decision model.

One request asks one route choice, plus which numbered table (only when the collection has
tables) and which numbered document (only when it has documents). The answer comes back as the
typed `RouteAnswers` model. Routes:
- hybrid: one fact from the documents' text (document search);
- multihop: facts linked across the documents, no table (document search, high graph weight);
- sql: one question over one table;
- multistep: several parts and at least one needs a table (planner and executor);
- summary: one whole text document (SummaryIndex); a table file is never summarized
  (owner, 2026-12-07), so a summary naming one becomes multistep;
- broad: themes across the collection (community reports), offered only when the caller
  enables it (GRAPH_BROAD_ROUTE, on trial 2026-12-07).
The model never writes query text. Any error or odd answer falls back to hybrid search, and the
reason is logged. Dataset table names are internal IDs, so the model sees numbered tables.
Prompt text lives in rag/prompts/prompts.py.
"""

import time
from typing import Any

from typesafe_sdk import Choice, ChoiceAnswer

from app.observability import get_logger
from app.observability.langfuse_tracing import generation
from app.observability.llm_usage import record_call
from app.rag.prompts.prompts import (
    DATASET_INSTRUCTIONS,
    DOCUMENT_INSTRUCTIONS,
    ROUTE_CRITERIA,
    ROUTE_INSTRUCTIONS,
)
from app.rag.structured.parse import is_table_file
from app.schema.models import DatasetSummary, DocumentSummary, RouteAnswers, RouteDecision

logger = get_logger(__name__)

FALLBACK_REASON = "Routing was unavailable, so the question uses document search."
NO_TABLES_REASON = "The collection has no tables, so the question uses document search."
TYPE_QUESTION = "query_type"
DATASET_QUESTION = "dataset"
DOCUMENT_QUESTION = "document"
# The table choice shows at most this many characters of columns per table.
MAX_TABLE_COLUMN_CHARS = 300
TABLE_LABELS = ("sql", "multistep")


def classify_question(
    client: Any, model: str, question: str, datasets: list[DatasetSummary],
    documents: list[DocumentSummary] | None = None, broad: bool = False,
) -> RouteDecision:
    """Return the route for a question. Failures and odd answers become hybrid search.

    broad offers the broad route (collection community reports) as one more choice.
    """
    documents = documents or []
    if not datasets and not documents:
        return RouteDecision(route="hybrid", reason=NO_TABLES_REASON)
    started = time.perf_counter()
    with generation("route-question", model, question) as call:
        try:
            questions = _questions(datasets, documents, broad)
            response = client.system_one(
                state=question, questions=questions, model=model, response_model=RouteAnswers
            )
        except Exception as error:
            logger.exception("route_classifier_failed")
            call.fail(type(error).__name__)
            return RouteDecision(route="hybrid", reason=FALLBACK_REASON)
        tokens = _record_usage(response, model, (time.perf_counter() - started) * 1000)
        decision = _validated(response, datasets, documents, broad)
        call.finish(decision.model_dump(), *tokens, metadata={"questions": _plain(questions)})
    logger.info(
        "question_routed", question=question, route=decision.route,
        dataset_number=decision.dataset_number, document_number=decision.document_number,
        confidence=decision.confidence, multihop=decision.multihop, reason=decision.reason,
    )
    return decision


def _plain(questions: dict[str, Choice]) -> dict[str, Any]:
    """Return the questions as plain dicts for the trace."""
    return {name: question.model_dump() for name, question in questions.items()}


def _record_usage(
    response: RouteAnswers, model: str, duration_ms: float
) -> tuple[int | None, int | None]:
    """Log the router call's tokens and return them."""
    usage = response.usage
    tokens = (usage.input_tokens, usage.output_tokens)
    record_call("route", response.model or model, *tokens, duration_ms)
    return tokens


def table_for(decision: RouteDecision, datasets: list[DatasetSummary]) -> str | None:
    """Return the table name the decision points at, or None for a non-table route."""
    return table_for_number(decision.dataset_number, datasets)


def document_for(
    decision: RouteDecision, documents: list[DocumentSummary]
) -> DocumentSummary | None:
    """Return the document the decision names, or None when no valid document was named."""
    number = decision.document_number
    if number is None or not 1 <= number <= len(documents):
        return None
    return documents[number - 1]


def table_for_number(number: int | None, datasets: list[DatasetSummary]) -> str | None:
    """Map a 1-based dataset number to its internal table name, or None when it is unknown."""
    if number is None or not 1 <= number <= len(datasets):
        return None
    return datasets[number - 1].table_name


def _questions(
    datasets: list[DatasetSummary], documents: list[DocumentSummary], broad: bool = False
) -> dict[str, Choice]:
    """Build the route choice, plus the table and document choices when there are any."""
    questions = {
        TYPE_QUESTION: Choice(
            instructions=ROUTE_INSTRUCTIONS,
            criteria=_route_criteria(datasets, bool(_text_documents(documents)), broad),
        )
    }
    if datasets:
        questions[DATASET_QUESTION] = Choice(
            instructions=DATASET_INSTRUCTIONS, criteria=_dataset_criteria(datasets)
        )
    files = _text_documents(documents)
    if files:
        questions[DOCUMENT_QUESTION] = Choice(instructions=DOCUMENT_INSTRUCTIONS, criteria=files)
    return questions


def _text_documents(documents: list[DocumentSummary]) -> dict[str, str]:
    """Number the text documents for the document choice, keeping their list numbers.

    Table files are left out: a table is never summarized (owner, 2026-12-07), so a question
    about one goes to sql (one table) or multistep (several parts).
    """
    return {
        str(number): f"file: {d.filename}"
        for number, d in enumerate(documents, start=1)
        if not is_table_file(d.filename)
    }


def _route_criteria(
    datasets: list[DatasetSummary], has_text: bool, broad: bool = False
) -> dict[str, str]:
    """Offer the table routes only with tables, summary only with text documents, broad only
    when enabled.

    The table routes name the table files (columns are in the table choice), so a question
    about a table file is not mistaken for a document question.
    """
    criteria = dict(ROUTE_CRITERIA)
    if not broad:
        del criteria["broad"]
    if not has_text:
        del criteria["summary"]
    if not datasets:
        for label in TABLE_LABELS:
            del criteria[label]
        return criteria
    files = ", ".join(dict.fromkeys(d.filename for d in datasets))
    for label in TABLE_LABELS:
        criteria[label] += f". Tables: {files}"
    return criteria


def _dataset_criteria(datasets: list[DatasetSummary]) -> dict[str, str]:
    """Describe each numbered table by its file, sheet, and columns (cut to the limit)."""
    return {
        str(number): (
            f"file: {d.filename}, sheet: {d.sheet_name}, "
            f"columns: {', '.join(d.columns)[:MAX_TABLE_COLUMN_CHARS]}"
        )
        for number, d in enumerate(datasets, start=1)
    }


def _number(answer: ChoiceAnswer | None, count: int) -> int | None:
    """Read a 1-based number from a choice answer, or None when it names no listed item."""
    if answer is None or not answer.choice.isdigit():
        return None
    number = int(answer.choice)
    return number if 1 <= number <= count else None


def _fallback(event: str, **details: Any) -> RouteDecision:
    """Log why the model's answer was not used, then send the question to hybrid search."""
    logger.warning(event, **details)
    return RouteDecision(route="hybrid", reason=FALLBACK_REASON)


def _validated(
    response: RouteAnswers, datasets: list[DatasetSummary], documents: list[DocumentSummary],
    broad: bool = False,
) -> RouteDecision:
    """Turn the typed answers into a decision. Anything odd becomes hybrid search."""
    label = response.query_type.choice
    confidence = response.query_type.confidence
    if label not in _route_criteria(datasets, bool(_text_documents(documents)), broad):
        return _fallback("router_route_unknown", choice=label)
    reason = f"Decision model chose {label} with confidence {confidence:.2f}."
    if label == "multihop":
        return RouteDecision(route="hybrid", multihop=True, confidence=confidence, reason=reason)
    if label == "summary":
        return _summary_decision(response, documents, confidence, reason)
    if label != "sql":
        return RouteDecision(route=label, confidence=confidence, reason=reason)
    number = _number(response.dataset, len(datasets))
    if number is None:
        choice = response.dataset.choice if response.dataset else None
        return _fallback("router_table_unknown", dataset_count=len(datasets), choice=choice)
    return RouteDecision(route="sql", dataset_number=number, confidence=confidence, reason=reason)


def _summary_decision(
    response: RouteAnswers, documents: list[DocumentSummary], confidence: float, reason: str
) -> RouteDecision:
    """Summarize the named text document. A table file is never named (it is not offered)."""
    number = _number(response.document, len(documents))
    if number is not None and is_table_file(documents[number - 1].filename):
        number = None
    return RouteDecision(
        route="summary", document_number=number, confidence=confidence, reason=reason
    )
