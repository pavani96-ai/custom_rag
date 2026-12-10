"""Pick a route for a question with the TypeSafe AI decision model.

One request asks one route choice, plus which numbered table (only when the collection has
tables) and which numbered document (only when it has documents). The answer comes back as the
typed `RouteAnswers` model. Routes:
- hybrid: facts from the documents' text (document search); a separate multihop choice says
  whether the facts are linked across the text, which turns up the graph weight (2026-12-08);
- sql: any question answered from the tables alone, in one query; with two or more tables a
  join choice names a second table the query joins (owner, 2026-12-08);
- multistep: needs both document text and a table (planner and executor); offered only when
  the collection has both;
- summary: one whole text document (SummaryIndex); a table file is never summarized
  (owner, 2026-12-07). A hybrid choice with a "yes" whole-document choice and one named
  document also becomes summary: a broad question about that document (owner, 2026-12-09);
- off_topic: about nothing in the collection; refused with no search when the router is at
  least `off_topic_min_confidence` sure, otherwise hybrid (owner, 2026-12-08).
A separate injection choice, asked in the same call, marks a prompt-injection or misuse attempt:
"yes" makes the decision `blocked`, refused with no search, whatever the route choice says
(2026-12-08). It is the only question check (the NeMo question rail was removed, owner).
A message that is only small talk (a greeting, thanks, goodbye) never reaches the router:
`small_talk_reply` answers it politely with no model call (owner, 2026-12-08).
The document choice also has "0" (no single document). The section choice (cited works or not)
was removed with the reference-list search filter (owner, 2026-12-08).
The model never writes query text. A call that still fails after the SDK's retries raises
RouterUnavailable, and an odd answer raises RouterAnswerInvalid; neither falls back to document
search (owner, 2026-12-08), and the reason is logged. Dataset table names are internal IDs, so
the model sees numbered tables.
Prompt text lives in rag/prompts/prompts.py.
"""

import time
from typing import Any

import structlog
from typesafe_sdk import Choice, ChoiceAnswer

from app.observability.metrics import record_call
from app.observability.tracing import generation
from app.rag.prompts.patterns import SMALL_TALK_PATTERNS
from app.rag.prompts.prompts import (
    DATASET_INSTRUCTIONS,
    DOCUMENT_INSTRUCTIONS,
    INJECTION_CRITERIA,
    INJECTION_INSTRUCTIONS,
    JOIN_DATASET_INSTRUCTIONS,
    MULTIHOP_CRITERIA,
    MULTIHOP_INSTRUCTIONS,
    NO_DOCUMENT_CRITERION,
    NO_JOIN_CRITERION,
    ROUTE_CRITERIA,
    ROUTE_INSTRUCTIONS,
    SMALL_TALK_REPLIES,
    WHOLE_DOCUMENT_CRITERIA,
    WHOLE_DOCUMENT_INSTRUCTIONS,
)
from app.rag.structured.table_ingest import is_table_file
from app.schema.models import DatasetSummary, DocumentSummary, RouteAnswers, RouteDecision

logger = structlog.get_logger(__name__)

NO_TABLES_REASON = "The collection has no tables, so the question uses document search."
TYPE_QUESTION = "query_type"
DATASET_QUESTION = "dataset"
JOIN_QUESTION = "join_dataset"
NO_JOIN = "0"
DOCUMENT_QUESTION = "document"
MULTIHOP_QUESTION = "multihop"
WHOLE_DOCUMENT_QUESTION = "whole_document"
INJECTION_QUESTION = "injection"
BLOCKED_REASON = "The router marked the question as a prompt-injection or misuse attempt."
NO_DOCUMENT = "0"
# The table choice shows at most this many characters of columns per table.
MAX_TABLE_COLUMN_CHARS = 300
# The off_topic criterion lists the documents' titles up to this many characters.
MAX_DOCUMENT_LIST_CHARS = 1500
TABLE_LABELS = ("sql", "multistep")


class RouterUnavailable(Exception):
    """The router call failed after the SDK's retries (busy, down, or misconfigured)."""


class RouterAnswerInvalid(Exception):
    """The router answered with a route or table that is not on offer."""


async def classify_question(
    client: Any, model: str, question: str, datasets: list[DatasetSummary],
    documents: list[DocumentSummary] | None = None, off_topic_min_confidence: float = 0.9,
) -> RouteDecision:
    """Return the route for a question. Raises RouterUnavailable or RouterAnswerInvalid.

    An off_topic choice below off_topic_min_confidence becomes hybrid, so only a confident one is
    refused unsearched.
    """
    documents = documents or []
    if not datasets and not documents:
        return RouteDecision(route="hybrid", reason=NO_TABLES_REASON)
    started = time.perf_counter()
    with generation("route-question", model, question) as call:
        try:
            questions = _questions(datasets, documents)
            response = await client.system_one(
                state=question, questions=questions, model=model, response_model=RouteAnswers
            )
        except Exception as error:
            logger.exception("route_classifier_failed")
            call.fail(type(error).__name__)
            raise RouterUnavailable(type(error).__name__) from error
        tokens = _record_usage(response, model, (time.perf_counter() - started) * 1000)
        probabilities = dict(response.query_type.probabilities)
        decision = _validated(response, datasets, documents, off_topic_min_confidence)
        call.finish(decision.model_dump(), *tokens, metadata={"questions": _plain(questions)})
    logger.info(
        "question_routed", question=question, route=decision.route,
        dataset_number=decision.dataset_number, join_dataset_number=decision.join_dataset_number,
        document_number=decision.document_number,
        confidence=decision.confidence, multihop=decision.multihop,
        reason=decision.reason, probabilities=probabilities,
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
    datasets: list[DatasetSummary], documents: list[DocumentSummary]
) -> dict[str, Choice]:
    """Build the route and injection choices, plus table, document, and multihop when they apply."""
    questions = {
        TYPE_QUESTION: Choice(
            instructions=ROUTE_INSTRUCTIONS,
            criteria=_route_criteria(datasets, _text_documents(documents)),
        ),
        INJECTION_QUESTION: Choice(
            instructions=INJECTION_INSTRUCTIONS, criteria=dict(INJECTION_CRITERIA)
        ),
    }
    if datasets:
        questions[DATASET_QUESTION] = Choice(
            instructions=DATASET_INSTRUCTIONS, criteria=_dataset_criteria(datasets)
        )
    if len(datasets) > 1:
        criteria = {NO_JOIN: NO_JOIN_CRITERION, **_dataset_criteria(datasets)}
        questions[JOIN_QUESTION] = Choice(instructions=JOIN_DATASET_INSTRUCTIONS, criteria=criteria)
    files = _text_documents(documents)
    if files:
        criteria = {NO_DOCUMENT: NO_DOCUMENT_CRITERION, **files}
        questions[DOCUMENT_QUESTION] = Choice(instructions=DOCUMENT_INSTRUCTIONS, criteria=criteria)
        questions[MULTIHOP_QUESTION] = Choice(
            instructions=MULTIHOP_INSTRUCTIONS, criteria=dict(MULTIHOP_CRITERIA)
        )
        questions[WHOLE_DOCUMENT_QUESTION] = Choice(
            instructions=WHOLE_DOCUMENT_INSTRUCTIONS, criteria=dict(WHOLE_DOCUMENT_CRITERIA)
        )
    return questions


def _text_documents(documents: list[DocumentSummary]) -> dict[str, str]:
    """Number the text documents for the document choice, keeping their list numbers.

    Each shows its file and, once read at ingest, its title. Table files are left out: a table
    is never summarized (owner, 2026-12-07), so a question about one goes to sql (one table) or
    multistep (several parts).
    """
    return {
        str(number): _document_label(d)
        for number, d in enumerate(documents, start=1)
        if not is_table_file(d.filename)
    }


def _document_label(document: DocumentSummary) -> str:
    """Describe a document for the router: its file, and its title when there is one."""
    if document.title:
        return f"file: {document.filename}, title: {document.title}"
    return f"file: {document.filename}"


def _route_criteria(datasets: list[DatasetSummary], texts: dict[str, str]) -> dict[str, str]:
    """Offer sql only with tables, summary only with text, and multistep only with both.

    Each choice is judged on its own criteria, so the route choice cannot see the document
    choice: off_topic lists the text documents, and the table routes name the table files
    (columns are in the table choice). Without the list, questions about a listed novel or
    paper were judged off_topic (2026-12-08 replay). off_topic is always offered.
    multistep is for questions that need document
    text and a table; a tables-only question is one sql query (owner, 2026-12-08).
    """
    criteria = dict(ROUTE_CRITERIA)
    if texts:
        criteria["off_topic"] += f". Documents: {_document_list(texts)}"
    else:
        del criteria["summary"]
        del criteria["multistep"]
    if not datasets:
        for label in TABLE_LABELS:
            criteria.pop(label, None)
        return criteria
    files = ", ".join(dict.fromkeys(d.filename for d in datasets))
    for label in TABLE_LABELS:
        if label in criteria:
            criteria[label] += f". Tables: {files}"
    return criteria


def _document_list(texts: dict[str, str]) -> str:
    """List the text documents' labels for a route criterion, cut to the limit."""
    return "; ".join(texts.values())[:MAX_DOCUMENT_LIST_CHARS]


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
    """Log why the model's answer cannot be used, then raise RouterAnswerInvalid."""
    logger.warning(event, **details)
    raise RouterAnswerInvalid(event)


def _validated(
    response: RouteAnswers, datasets: list[DatasetSummary], documents: list[DocumentSummary],
    off_topic_min_confidence: float = 0.9,
) -> RouteDecision:
    """Turn the typed answers into a decision. Anything odd raises RouterAnswerInvalid."""
    if _is_injection(response):
        return RouteDecision(route="blocked", reason=BLOCKED_REASON)
    label = response.query_type.choice
    confidence = response.query_type.confidence
    if label not in _route_criteria(datasets, _text_documents(documents)):
        return _fallback("router_route_unknown", choice=label)
    reason = f"Decision model chose {label} with confidence {confidence:.2f}."
    search = _search_choices(response, documents)
    if label == "off_topic":
        refused = confidence >= off_topic_min_confidence
        return RouteDecision(
            route="off_topic" if refused else "hybrid", confidence=confidence, reason=reason,
            multihop=not refused and _is_multihop(response), **search,
        )
    if label == "summary":
        return _summary_decision(response, documents, confidence, reason)
    if label == "hybrid" and _wants_whole_document(response, search):
        return _summary_decision(response, documents, confidence, reason)
    if label == "hybrid":
        return RouteDecision(
            route="hybrid", multihop=_is_multihop(response), confidence=confidence,
            reason=reason, **search,
        )
    if label != "sql":
        return RouteDecision(route=label, confidence=confidence, reason=reason, **search)
    number = _number(response.dataset, len(datasets))
    if number is None:
        choice = response.dataset.choice if response.dataset else None
        return _fallback("router_table_unknown", dataset_count=len(datasets), choice=choice)
    return RouteDecision(
        route="sql", dataset_number=number, confidence=confidence, reason=reason,
        join_dataset_number=_join_number(response, number, len(datasets)),
    )


def _is_injection(response: RouteAnswers) -> bool:
    """True when the injection choice marks the question as a misuse attempt."""
    return response.injection is not None and response.injection.choice == "yes"


def _is_multihop(response: RouteAnswers) -> bool:
    """True when the multihop choice says the answer links facts across the text."""
    return response.multihop is not None and response.multihop.choice == "yes"


def _wants_whole_document(response: RouteAnswers, search: dict[str, Any]) -> bool:
    """True for a broad question about one named document: the SummaryIndex reads all of it."""
    asked = response.whole_document is not None and response.whole_document.choice == "yes"
    return asked and search["document_number"] is not None


def _join_number(response: RouteAnswers, number: int, count: int) -> int | None:
    """Return the second table a sql query joins, or None for "0", the same table, or no table."""
    join = _number(response.join_dataset, count)
    return None if join == number else join


def _search_choices(response: RouteAnswers, documents: list[DocumentSummary]) -> dict[str, Any]:
    """Return the document number the router chose (text documents only)."""
    number = _number(response.document, len(documents))
    if number is not None and is_table_file(documents[number - 1].filename):
        number = None
    return {"document_number": number}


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


def small_talk_reply(message: str) -> str | None:
    """Return the polite fixed reply when the whole message is small talk, else None."""
    text = " ".join(message.lower().split())
    for kind, pattern in SMALL_TALK_PATTERNS.items():
        if pattern.match(text):
            return SMALL_TALK_REPLIES[kind]
    return None
