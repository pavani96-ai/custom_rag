"""SQL route: answer a tables-only question with one checked, read-only query.

The router names the table (and a second table to join); the model writes the SQL, the
guard checks it, and the computed value is the answer. A failed query returns HTTP 502,
never a document-search answer.
"""

from uuid import UUID

from fastapi import HTTPException

from app.config.settings import Settings
from app.db.database import AsyncDb
from app.observability.logs import get_logger
from app.rag.providers.llm import build_plan_llm
from app.rag.routing.classifier import table_for
from app.rag.routing.datasets import table_aliases
from app.rag.structured.table_query import answer_from_dataset, answer_from_datasets
from app.schema.models import Answer, DatasetSummary, RouteDecision

logger = get_logger(__name__)


TABLE_FAILED = (
    "I could not get an answer from {table}: the query failed or matched no rows. "
    "Rephrase the question, or try again shortly."
)


NAME_A_TABLE = "Name the table this question is about:"


async def answer_table(
    db: AsyncDb, settings: Settings, collection_id: UUID, question: str,
    decision: RouteDecision, datasets: list[DatasetSummary],
) -> Answer:
    """Answer from the chosen table (the only one when the router named none) in one query.

    When the router named a second table, the one query joins the two (owner, 2026-12-08: a
    tables-only question never goes to the planner). With several tables and none named, asks
    the user to name one. Raises a 502 when the query fails: document search cannot answer a
    table question, so there is no fallback.
    """
    table_name = table_for(decision, datasets)
    if table_name is None and len(datasets) == 1:
        table_name = datasets[0].table_name
    if table_name is None:
        return Answer(answer=_table_prompt(datasets), sources=[], retrieved_contexts=None)
    joined = None
    if decision.dataset_number and decision.join_dataset_number:
        numbers = [decision.dataset_number, decision.join_dataset_number]
        joined = joined_tables(numbers, datasets)
    text = await table_text(settings, db, collection_id, table_name, question, joined)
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


async def table_text(
    settings: Settings, db: AsyncDb, collection_id: UUID, table_name: str, question: str,
    joined: list[tuple[str, str]] | None = None,
) -> str | None:
    """Return the table's answer text, or None when the table is absent or the query fails.

    joined lists (SQL name, table name) pairs, main table first, when the query joins tables.
    """
    try:
        llm = build_plan_llm(
            settings, settings.table_sql_thinking_level, settings.table_sql_model,
            settings.table_sql_model_timeout_ms,
        )
        if joined:
            result = await answer_from_datasets(
                settings=settings, llm=llm, app_db=db, collection_id=collection_id,
                tables=joined, question=question,
            )
        else:
            result = await answer_from_dataset(
                settings=settings, llm=llm, app_db=db, collection_id=collection_id,
                table_name=table_name, question=question,
            )
    except Exception:
        logger.exception("table_answer_failed", table_name=table_name)
        return None
    return None if result is None else result.answer


def joined_tables(
    numbers: list[int | None], datasets: list[DatasetSummary]
) -> list[tuple[str, str]]:
    """Return (SQL name, table name) for each numbered table of one joined query, main first."""
    aliases = table_aliases(datasets)
    return [
        (aliases[number - 1], datasets[number - 1].table_name) for number in numbers if number
    ]
