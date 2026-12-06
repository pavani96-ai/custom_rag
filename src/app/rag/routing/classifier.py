"""Pick a route for a question with the TypeSafe AI decision model.

One request asks: the route (hybrid, sql, summary, or multistep), which numbered table a sql
question uses, which numbered document a summary covers, and whether the user wants a whole
document summarized. A summary choice without that intent becomes hybrid, so a fact question
about a named document is not answered with a summary.
The model never writes query text. Any error or odd answer falls back to hybrid search, and the
reason is logged so the fallback can be explained.
Dataset table names are internal IDs, so the model sees numbered datasets and answers with a number.
"""

import time
from typing import Any

from app.observability import get_logger
from app.observability.langfuse_tracing import generation
from app.observability.llm_usage import record_call
from app.schema.models import DatasetSummary, DocumentSummary, RouteDecision

logger = get_logger(__name__)

FALLBACK_REASON = "Routing was unavailable, so the question uses document search."
NO_TABLES_REASON = "The collection has no tables, so the question uses document search."
TYPE_QUESTION = "query_type"
DATASET_QUESTION = "dataset"
WHOLE_DOCUMENT_QUESTION = "whole_document"
WHOLE_DOCUMENT_THRESHOLD = 0.5
# The route criteria show at most this many characters of columns per table.
MAX_TABLE_COLUMN_CHARS = 300
MULTIHOP_QUESTION = "multihop"
NEEDS_TABLE_QUESTION = "needs_table"
YES_THRESHOLD = 0.5
DOCUMENT_QUESTION = "document"
DOCUMENT_INSTRUCTIONS = (
    "Which numbered document does this summary question cover? Answer with its number."
)

ROUTE_CRITERIA = {
    "hybrid": (
        "One question answered from the text of documents (PDF, DOCX, slides), including "
        "specific facts, definitions, examples, or dates. Not for totals, counts, averages, "
        "rankings, or comparisons over the columns of a table"
    ),
    "sql": (
        "One question answered from rows of one numbered table: look up, filter, list, count, "
        "rank, or calculate, including the fields of one record, totals over a date range "
        "(a month, quarter, half-year, or year), and a percent change, ratio, or share that "
        "one query over the table can compute"
    ),
    "summary": (
        "Summarize or give an overview of one whole document, including its overall story, "
        "plot, or how it ends"
    ),
    "multistep": (
        "The question has several parts, or one part needs the answer of another, from tables, "
        "documents, or both, including broad questions about table data that need several "
        "separate results"
    ),
}
TYPE_INSTRUCTIONS = "Select the retrieval strategy required to answer the user query."
DATASET_INSTRUCTIONS = "Which numbered table does this question use? Answer with its number."
WHOLE_DOCUMENT_INSTRUCTIONS = (
    "Does the user ask for a summary or overview of a whole document (including its overall "
    "story, plot, outcome, or ending), rather than specific facts from it?"
)
WHOLE_DOCUMENT_CRITERIA = {
    "true": (
        "Asks to summarize or give an overview of a whole document, or how the whole story or "
        "document ends or turns out"
    ),
    "false": "Asks for specific facts, values, examples, or a calculation",
}
MULTIHOP_INSTRUCTIONS = (
    "Does answering need facts from different places in the text linked together (for example "
    "who did one thing and what that person did elsewhere), rather than one fact in one place?"
)
MULTIHOP_CRITERIA = {
    "true": "Links two or more facts found in different parts of a document",
    "false": "Asks for one fact, or a whole-document summary, or a calculation over a table",
}
NEEDS_TABLE_INSTRUCTIONS = "Does answering need numbers or rows from a table?"
NEEDS_TABLE_CRITERIA = {
    "true": "Needs a total, count, ratio, ranking, or value read from a table",
    "false": "Can be answered from the text of documents alone",
}


def classify_question(
    client: Any,
    model: str,
    question: str,
    datasets: list[DatasetSummary],
    documents: list[DocumentSummary] | None = None,
) -> RouteDecision:
    """Return the route for a question. Failures and odd answers become hybrid search."""
    documents = documents or []
    if not datasets and not documents:
        return RouteDecision(route="hybrid", reason=NO_TABLES_REASON)
    started = time.perf_counter()
    with generation("route-question", model, question) as call:
        try:
            questions = _questions(datasets, documents)
            response = client.system_one(state=question, questions=questions, model=model)
        except Exception as error:
            logger.exception("route_classifier_failed")
            call.fail(type(error).__name__)
            return RouteDecision(route="hybrid", reason=FALLBACK_REASON)
        tokens = _record_usage(response, model, (time.perf_counter() - started) * 1000)
        decision = _validated(response, datasets, documents)
        call.finish(decision.model_dump(), *tokens, metadata={"questions": questions})
    logger.info(
        "question_routed",
        question=question,
        route=decision.route,
        dataset_number=decision.dataset_number,
        document_number=decision.document_number,
        confidence=decision.confidence,
        multihop=decision.multihop,
        reason=decision.reason,
    )
    return decision


def _record_usage(
    response: Any, model: str, duration_ms: float
) -> tuple[int | None, int | None]:
    """Log the router call's tokens and return them. The response reports usage when it can."""
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    tokens = (
        input_tokens if isinstance(input_tokens, int) else None,
        output_tokens if isinstance(output_tokens, int) else None,
    )
    record_call("route", str(getattr(response, "model", None) or model), *tokens, duration_ms)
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
    datasets: list[DatasetSummary], documents: list[DocumentSummary]
) -> dict[str, Any]:
    """Build the questions for one decision request. Table and document numbers only when given."""
    questions: dict[str, Any] = {
        TYPE_QUESTION: {
            "type": "choice",
            "instructions": TYPE_INSTRUCTIONS,
            "criteria": _route_criteria(datasets),
        },
        WHOLE_DOCUMENT_QUESTION: {
            "type": "noul",
            "instructions": WHOLE_DOCUMENT_INSTRUCTIONS,
            "criteria": dict(WHOLE_DOCUMENT_CRITERIA),
        },
    }
    questions[MULTIHOP_QUESTION] = {
        "type": "noul",
        "instructions": MULTIHOP_INSTRUCTIONS,
        "criteria": dict(MULTIHOP_CRITERIA),
    }
    if datasets:
        questions[NEEDS_TABLE_QUESTION] = {
            "type": "noul",
            "instructions": NEEDS_TABLE_INSTRUCTIONS,
            "criteria": dict(NEEDS_TABLE_CRITERIA),
        }
        questions[DATASET_QUESTION] = {
            "type": "choice",
            "instructions": DATASET_INSTRUCTIONS,
            "criteria": _dataset_criteria(datasets),
        }
    if documents:
        questions[DOCUMENT_QUESTION] = {
            "type": "choice",
            "instructions": DOCUMENT_INSTRUCTIONS,
            "criteria": _document_criteria(documents),
        }
    return questions


def _route_criteria(datasets: list[DatasetSummary]) -> dict[str, str]:
    """Offer the sql route only when the collection has tables, and list the tables it has.

    The route question is answered separately from the table question, so the table routes
    name the tables and their columns; otherwise a question about a column looks like a
    document question.
    """
    criteria = dict(ROUTE_CRITERIA)
    if not datasets:
        del criteria["sql"]
        return criteria
    tables = f" Tables here: {_tables_text(datasets)}"
    criteria["sql"] += tables
    criteria["multistep"] += tables
    return criteria


def _tables_text(datasets: list[DatasetSummary]) -> str:
    """Name each table by its file and columns, with the columns cut to the limit."""
    return "; ".join(
        f"{d.filename} ({', '.join(d.columns)[:MAX_TABLE_COLUMN_CHARS]})" for d in datasets
    )


def _document_criteria(documents: list[DocumentSummary]) -> dict[str, str]:
    """Describe each numbered document by its file name."""
    return {str(number): f"file: {d.filename}" for number, d in enumerate(documents, start=1)}


def _dataset_criteria(datasets: list[DatasetSummary]) -> dict[str, str]:
    """Describe each numbered dataset by its file, sheet, and columns."""
    return {
        str(number): f"file: {d.filename}, sheet: {d.sheet_name}, columns: {', '.join(d.columns)}"
        for number, d in enumerate(datasets, start=1)
    }


def _choice_answer(response: Any, name: str) -> Any:
    """Return the named choice answer from a response, or None when it is missing."""
    answers = getattr(response, "answers", None) or {}
    answer = answers.get(name)
    if getattr(answer, "type", None) != "choice" or not isinstance(
        getattr(answer, "choice", None), str
    ):
        return None
    return answer


def _whole_document_score(response: Any) -> float | None:
    """Read the whole-document score, or None when it is missing or unreadable."""
    return _score(response, WHOLE_DOCUMENT_QUESTION)


def _score(response: Any, name: str) -> float | None:
    """Read a yes/no question's score, or None when it is missing or unreadable."""
    answers = getattr(response, "answers", None) or {}
    answer = answers.get(name)
    score = getattr(answer, "noul", None)
    if getattr(answer, "type", None) != "noul" or not isinstance(score, int | float):
        return None
    return float(score)


def _dataset_number(response: Any, datasets: list[DatasetSummary]) -> int | None:
    """Read the table number from the dataset answer, or None when it names no dataset."""
    answer = _choice_answer(response, DATASET_QUESTION)
    if answer is None or not answer.choice.isdigit():
        return None
    number = int(answer.choice)
    return number if table_for_number(number, datasets) else None


def _document_number(response: Any, documents: list[DocumentSummary]) -> int | None:
    """Read the document number from the document answer, or None when it names none."""
    answer = _choice_answer(response, DOCUMENT_QUESTION)
    if answer is None or not answer.choice.isdigit():
        return None
    number = int(answer.choice)
    return number if 1 <= number <= len(documents) else None


def _dataset_choice(response: Any) -> str | None:
    """Return the raw table choice for logging, or None when the answer is missing."""
    answer = _choice_answer(response, DATASET_QUESTION)
    return None if answer is None else answer.choice


def _fallback(event: str, **details: Any) -> RouteDecision:
    """Log why the model's answer was not used, then send the question to hybrid search."""
    logger.warning(event, **details)
    return RouteDecision(route="hybrid", reason=FALLBACK_REASON)


def _validated(
    response: Any, datasets: list[DatasetSummary], documents: list[DocumentSummary]
) -> RouteDecision:
    """Check the type and table answers. Anything odd becomes hybrid search."""
    type_answer = _choice_answer(response, TYPE_QUESTION)
    if type_answer is None:
        return _fallback("router_output_invalid", output_type=type(response).__name__)
    route = type_answer.choice
    if route not in _route_criteria(datasets):
        return _fallback("router_route_unknown", choice=route)
    reason = f"Decision model chose {route} with confidence {type_answer.confidence:.2f}."
    if route == "summary":
        return _summary_decision(response, documents, type_answer.confidence, reason)
    if route != "sql":
        return _document_decision(response, route, type_answer.confidence, reason)
    number = _dataset_number(response, datasets)
    if number is None:
        return _fallback(
            "router_table_unknown",
            dataset_count=len(datasets),
            choice=_dataset_choice(response),
        )
    return RouteDecision(
        route="sql",
        dataset_number=number,
        confidence=type_answer.confidence,
        reason=reason,
    )


def _document_decision(
    response: Any, route: str, confidence: float, reason: str
) -> RouteDecision:
    """Mark multihop questions. A multistep question that needs no table uses hybrid search.

    The planner and executor stay for questions that need a table. A document-only question
    is answered by hybrid search with a higher graph weight, one model call fewer than a plan.
    A missing answer keeps the route and leaves multihop off.
    """
    multihop = (_score(response, MULTIHOP_QUESTION) or 0.0) >= YES_THRESHOLD
    needs_table = _score(response, NEEDS_TABLE_QUESTION)
    if route == "multistep" and needs_table is not None and needs_table < YES_THRESHOLD:
        return RouteDecision(
            route="hybrid",
            multihop=True,
            confidence=confidence,
            reason=f"{reason} It needs no table, so it uses document search with the graph.",
        )
    return RouteDecision(route=route, multihop=multihop, confidence=confidence, reason=reason)


def _summary_decision(
    response: Any, documents: list[DocumentSummary], confidence: float, reason: str
) -> RouteDecision:
    """Keep summary only when the user wants a whole document summarized; otherwise use hybrid."""
    score = _whole_document_score(response)
    if score is None or score < WHOLE_DOCUMENT_THRESHOLD:
        logger.info("router_summary_downgraded", whole_document=score)
        return RouteDecision(
            route="hybrid",
            confidence=confidence,
            reason=f"{reason} The question asks for facts, so it uses document search.",
        )
    return RouteDecision(
        route="summary",
        document_number=_document_number(response, documents),
        confidence=confidence,
        reason=reason,
    )
