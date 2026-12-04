"""Pick a route for a question with the TypeSafe AI decision model.

One request asks: the route (hybrid, sql, summary, or multistep), which numbered table a sql
question uses, which numbered document a summary covers, and whether the user wants a whole
document summarized. A summary choice without that intent becomes hybrid, so a fact question
about a named document is not answered with a summary.
The model never writes query text. Any error or odd answer falls back to hybrid search, and the
reason is logged so the fallback can be explained.
Dataset table names are internal IDs, so the model sees numbered datasets and answers with a number.
"""

from typing import Any

from app.observability import get_logger
from app.schema.models import DatasetSummary, DocumentSummary, RouteDecision

logger = get_logger(__name__)

FALLBACK_REASON = "Routing was unavailable, so the question uses document search."
NO_TABLES_REASON = "The collection has no tables, so the question uses document search."
TYPE_QUESTION = "query_type"
DATASET_QUESTION = "dataset"
WHOLE_DOCUMENT_QUESTION = "whole_document"
WHOLE_DOCUMENT_THRESHOLD = 0.5
DOCUMENT_QUESTION = "document"
DOCUMENT_INSTRUCTIONS = (
    "Which numbered document does this summary question cover? Answer with its number."
)

ROUTE_CRITERIA = {
    "hybrid": (
        "One question answered from the text of documents (PDF, DOCX, slides), including "
        "specific facts, definitions, examples, or dates"
    ),
    "sql": (
        "One question answered from rows of one numbered table: look up, filter, list, count, "
        "or calculate, including the fields of one record"
    ),
    "summary": "Summarize or give an overview of one whole document",
    "multistep": (
        "The question has several parts, or one part needs the answer of another, from tables, "
        "documents, or both"
    ),
}
TYPE_INSTRUCTIONS = "Select the retrieval strategy required to answer the user query."
DATASET_INSTRUCTIONS = "Which numbered table does this question use? Answer with its number."
WHOLE_DOCUMENT_INSTRUCTIONS = (
    "Does the user ask for a summary or overview of a whole document, rather than specific facts "
    "from it?"
)
WHOLE_DOCUMENT_CRITERIA = {
    "true": "Asks to summarize or give an overview of a whole document",
    "false": "Asks for specific facts, values, examples, or a calculation",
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
    try:
        questions = _questions(datasets, documents)
        response = client.system_one(state=question, questions=questions, model=model)
    except Exception:
        logger.exception("route_classifier_failed")
        return RouteDecision(route="hybrid", reason=FALLBACK_REASON)
    decision = _validated(response, datasets, documents)
    logger.info(
        "question_routed",
        question=question,
        route=decision.route,
        dataset_number=decision.dataset_number,
        document_number=decision.document_number,
        confidence=decision.confidence,
        reason=decision.reason,
    )
    return decision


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
    if datasets:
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
    """Offer the sql route only when the collection has tables."""
    criteria = dict(ROUTE_CRITERIA)
    if not datasets:
        del criteria["sql"]
    return criteria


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
    answers = getattr(response, "answers", None) or {}
    answer = answers.get(WHOLE_DOCUMENT_QUESTION)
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
        return RouteDecision(route=route, confidence=type_answer.confidence, reason=reason)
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
