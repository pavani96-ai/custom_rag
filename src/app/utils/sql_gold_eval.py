"""Golden-SQL eval: does the SQL our workflow ran return the same result as a golden query?

Each item has a question and a golden SQL query. The golden query runs through the same guard
and read-only collection session as model SQL. The question goes through the whole workflow
(`/ask?include_sql=true`: rewrite, router, SQL writer, guard, PostgreSQL), and the last query it
ran is compared with the golden result (results, not query text; see sql_result_match).

The runner in ops/sql_eval.py sends the items, outputs, and scores to Langfuse when keys are
set. Evaluations are plain dicts, so this module does not need the Langfuse package.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from app.config.settings import Settings
from app.db.dataset_access import collection_session
from app.observability.sql_capture import json_value
from app.rag.routing.datasets import list_datasets
from app.rag.structured.flatten import MAIN_TABLE
from app.rag.structured.query import readonly_connection
from app.rag.structured.sql_query import run_select
from app.rag.structured.table_schema import TableSet, table_set
from app.utils.eval_checks import value_present
from app.utils.sql_result_match import compare_results
from app.utils.v4_eval import fact_present

AskFunction = Callable[[str], dict[str, Any]]


class GoldError(ValueError):
    """A golden query cannot be used: it fails, or its result lacks the expected values."""


def load_gold(path: Path) -> dict[str, Any]:
    """Read the golden-SQL file: table_file and items with id, question, and gold_sql."""
    return json.loads(path.read_text())


def gold_results(
    settings: Settings, collection_id: UUID, gold: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Run every golden query once and return {item id: {columns, rows}}. Raises GoldError."""
    tables = _gold_tables(settings, collection_id, gold["table_file"])
    results: dict[str, dict[str, Any]] = {}
    with readonly_connection(settings) as conn:
        with collection_session(conn, collection_id, settings.table_sql_timeout_ms) as cur:
            for item in gold["items"]:
                results[item["id"]] = _run_gold(
                    conn, cur, tables, item, settings.table_max_result_rows
                )
    return results


def workflow_output(answer: dict[str, Any]) -> dict[str, Any]:
    """Keep what the eval needs from an /ask answer: route, rewrite, last query, and answer."""
    queries = answer.get("executed_sql") or []
    last = queries[-1] if queries else None
    return {
        "route": answer.get("route"), "standalone_question": answer.get("standalone_question"),
        "sql": last["sql"] if last else None, "columns": last["columns"] if last else [],
        "rows": last["rows"] if last else None, "query_count": len(queries),
        "answer": answer.get("answer", ""),
    }


def evaluate(output: dict[str, Any], expected: dict[str, Any]) -> list[dict[str, Any]]:
    """Score one item: result match, exact match, and whether the sql route answered."""
    route_is_sql = output.get("route") == "sql"
    if output.get("rows") is None:
        detail = f"no table query ran (route {output.get('route')})"
        match = exact = False
    else:
        result = compare_results(expected["rows"], output["rows"])
        match, exact, detail = result.match, result.exact, result.detail
    if not match and answer_has_gold_numbers(output, expected):
        match, detail = True, "multistep: every gold number is in the final answer"
    return [
        _score("execution_accuracy", match, detail), _score("exact_result", exact, detail),
        _score("route_is_sql", route_is_sql, f"route {output.get('route')}"),
    ]


def answer_has_gold_numbers(output: dict[str, Any], expected: dict[str, Any]) -> bool:
    """True when a multistep answer states every number of the golden result.

    A multistep plan answers in several queries, so the last query holds only one part of the
    golden rows. Its final answer is checked instead: each numeric golden cell must appear in it
    (text cells such as tickers are skipped, since the answer may name the company instead).
    """
    if output.get("route") != "multistep":
        return False
    numbers = [
        cell
        for row in expected["rows"]
        for cell in row
        if isinstance(cell, (int, float)) and not isinstance(cell, bool)
    ]
    answer = str(output.get("answer", ""))
    return bool(numbers) and all(fact_present(str(number), answer) for number in numbers)


def dataset_item(item: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    """Build one Langfuse dataset item: the question in, the golden query and rows out."""
    return {
        "input": {"question": item["question"]},
        "expected_output": {"gold_sql": item["gold_sql"], **gold},
        "metadata": {"question_id": item["id"], "kind": item["kind"]},
    }


def run_local(
    gold: dict[str, Any], results: dict[str, dict[str, Any]], ask: AskFunction
) -> list[dict[str, Any]]:
    """Run every item without Langfuse and return one report row per item."""
    rows = []
    for item in gold["items"]:
        output = safe_output(ask, item["question"])
        scores = evaluate(output, results[item["id"]])
        rows.append(report_row(item, output, scores))
    return rows


def report_row(
    item: dict[str, Any], output: dict[str, Any], scores: list[dict[str, Any]]
) -> dict[str, Any]:
    """One item of the local report: the question, gold, what ran, and the scores."""
    return {
        "id": item["id"], "kind": item["kind"], "question": item["question"],
        "gold_sql": item["gold_sql"], "output": output,
        "scores": {score["name"]: score["value"] for score in scores},
        "detail": scores[0]["comment"],
    }


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Share of items that passed each score."""
    names = ["execution_accuracy", "exact_result", "route_is_sql"]
    total = len(rows)
    return {
        "items": total,
        **{
            name: sum(row["scores"][name] for row in rows) / total if total else None
            for name in names
        },
    }


def summary_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Printable lines: the accuracy, then PASS or FAIL per question with its detail."""
    passed = sum(row["scores"]["execution_accuracy"] for row in rows)
    lines = [f"EXECUTION ACCURACY: {passed / len(rows):.0%} ({passed}/{len(rows)})"]
    for row in rows:
        mark = "PASS" if row["scores"]["execution_accuracy"] else "FAIL"
        lines.append(f"[{mark}] {row['id']:>4} {row['question'][:60]:<62} {row['detail']}")
    return lines


def safe_output(ask: AskFunction, question: str) -> dict[str, Any]:
    """Ask the workflow; a failed request is an output with no query and the error."""
    try:
        return workflow_output(ask(question))
    except Exception as error:  # noqa: BLE001 - one failed request must not stop the eval
        return {**workflow_output({}), "error": f"{type(error).__name__}: {error}"}


def _score(name: str, value: bool, comment: str) -> dict[str, Any]:
    """A boolean Langfuse score as a plain dict."""
    return {"name": name, "value": bool(value), "comment": comment, "data_type": "BOOLEAN"}


def _gold_tables(settings: Settings, collection_id: UUID, filename: str) -> TableSet:
    """Find the collection's table for the file, under the short name the SQL uses."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        names = [
            item.table_name
            for item in list_datasets(conn, collection_id)
            if item.filename == filename
        ]
        tables = table_set(conn, collection_id, [(MAIN_TABLE, names[0])]) if names else None
    if tables is None:
        raise GoldError(f"{filename} is not a table in collection {collection_id}")
    return tables


def _run_gold(
    conn: psycopg.Connection, cur: psycopg.Cursor, tables: TableSet, item: dict[str, Any],
    max_rows: int,
) -> dict[str, Any]:
    """Run one golden query and check its result holds the item's expected values."""
    try:
        result = run_select(conn, cur, item["gold_sql"], tables.names(), {}, max_rows)
    except Exception as error:
        raise GoldError(f"golden SQL of {item['id']} failed: {error}") from error
    rows = [[json_value(cell) for cell in row] for row in result.rows]
    text = " ".join(str(cell) for row in rows for cell in row)
    missing = [value for value in item.get("expected_values", []) if not value_present(value, text)]
    if missing:
        raise GoldError(f"golden result of {item['id']} lacks expected values {missing}")
    return {"columns": result.columns, "rows": rows}
