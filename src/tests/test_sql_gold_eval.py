"""Golden-SQL eval: result comparison, SQL capture, /ask include_sql, and scoring. No services."""

import contextvars
import datetime
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.api import routes
from app.config.settings import Settings
from app.observability import sql_capture
from app.rag.structured.sql_query import QueryResult
from app.schema.models import Answer, AskIn
from app.utils import sql_gold_eval
from app.utils.sql_result_match import compare_results

GOLD_ITEM = {
    "id": "R04", "kind": "ranking", "question": "Top product in South?",
    "gold_sql": "SELECT product, sum(quantity) FROM t", "expected_values": ["Keyboard"],
}


def test_same_rows_in_another_order_and_type_match() -> None:
    """Row order, column order, Decimal vs float, and rounding beyond 2 places do not matter."""
    gold = [["Online", 411], ["Phone", 406]]
    got = [[Decimal("406"), "phone"], [411.0, "Online"]]
    result = compare_results(gold, got)
    assert (result.match, result.exact) == (True, True)
    assert compare_results([[15.27]], [[Decimal("15.2687051")]]).match


def test_extra_columns_match_but_are_not_exact() -> None:
    """The workflow may add a column next to the asked-for one."""
    result = compare_results([["Small Business", 31.55]], [["Small Business", 7.23, 31.5494]])
    assert (result.match, result.exact) == (True, False)
    assert "1 extra" in result.detail


@pytest.mark.parametrize(
    ("gold", "got", "reason"),
    [
        ([[31.55]], [[0.3155]], "values differ"),
        ([["Laptop"]], [["Laptop"], ["Tablet"]], "expected 1 rows, got 2"),
        ([["South", 195663.08]], [[195663.08]], "expected 2 columns, got 1"),
        ([[1]], [], "expected 1 rows, got 0"),
    ],
)
def test_different_results_do_not_match(gold: list, got: list, reason: str) -> None:
    """Changed units, extra or missing rows, and missing columns fail with a reason."""
    result = compare_results(gold, got)
    assert not result.match
    assert result.detail == reason


def test_a_month_written_as_its_first_day_equals_the_month() -> None:
    """date_trunc('month') and to_char(..., 'YYYY-MM') give the same month."""
    first_day = datetime.datetime(2024, 7, 1, tzinfo=datetime.UTC)
    assert compare_results([[first_day, 94157.29]], [["2024-07", "94157.29"]]).match
    assert not compare_results([["2024-07-02"]], [["2024-07"]]).match


def test_queries_are_kept_only_inside_capture_and_across_step_threads() -> None:
    """Outside capture nothing is kept; executor-style threads add to the same list."""
    sql_capture.record_query("SELECT 1", ["x"], [(1,)])
    with sql_capture.capture_sql() as queries:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for number in (1, 2):
                pool.submit(
                    contextvars.copy_context().run, sql_capture.record_query, f"SELECT {number}",
                    ["n"], [(Decimal(number),)],
                ).result()
    assert [query.sql for query in queries] == ["SELECT 1", "SELECT 2"]
    assert queries[0].rows == [[1.0]]


def _patch_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch /ask so its answer runs one table query with the model's short table name."""
    monkeypatch.setattr(routes, "authorize_collection", lambda *args: "ws")
    monkeypatch.setattr(routes, "ask_history", lambda *args: ([], ""))
    monkeypatch.setattr(routes, "collection_catalog", lambda *args: "")
    monkeypatch.setattr(routes, "rewrite_question", lambda settings, question, *args: question)

    def answer(*args: Any) -> Answer:
        """Run a fake table query and return a table answer."""
        sql_capture.record_query("SELECT sum(revenue) FROM t", ["sum"], [(Decimal("1.5"),)])
        return Answer(answer="1.5", sources=[], route="sql")

    monkeypatch.setattr(routes, "answer_routed", answer)


def test_ask_reports_the_sql_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """include_sql adds the query the model wrote (short names, no ds table) and its rows."""
    _patch_ask(monkeypatch)
    body = AskIn(query="Total revenue?")
    plain = routes.ask_collection(uuid4(), body, Mock(), Mock(), settings=Settings())
    assert plain.executed_sql is None
    shown = routes.ask_collection(
        uuid4(), body, Mock(), Mock(), include_sql=True, settings=Settings()
    )
    assert shown.executed_sql is not None
    assert [(q.sql, q.rows) for q in shown.executed_sql] == [
        ("SELECT sum(revenue) FROM t", [[1.5]])
    ]
    assert "ds." not in shown.model_dump_json()


def _answer(rows: list | None, route: str = "sql") -> dict[str, Any]:
    """An /ask JSON answer with one table query, or none."""
    queries = (
        []
        if rows is None
        else [
            {"sql": "SELECT 0", "columns": ["a"], "rows": [[0]]},
            {"sql": "SELECT last", "columns": ["product", "units"], "rows": rows},
        ]
    )
    return {"answer": "x", "route": route, "executed_sql": queries}


def test_the_last_query_is_scored_against_the_gold_rows() -> None:
    """The workflow's last query is compared; route_is_sql reports the route."""
    output = sql_gold_eval.workflow_output(_answer([["Keyboard", 74]], route="multistep"))
    assert (output["sql"], output["query_count"]) == ("SELECT last", 2)
    scores = sql_gold_eval.evaluate(output, {"rows": [["Keyboard", 74]]})
    assert {s["name"]: s["value"] for s in scores} == {
        "execution_accuracy": True, "exact_result": True, "route_is_sql": False,
    }
    assert all(s["data_type"] == "BOOLEAN" for s in scores)


def test_no_query_or_a_failed_request_fails_the_item() -> None:
    """A document answer or an API error scores 0 with the reason, and the run goes on."""
    gold = {"items": [GOLD_ITEM, {**GOLD_ITEM, "id": "R05"}]}
    results = {"R04": {"rows": [["Keyboard", 74]]}, "R05": {"rows": [["Keyboard", 74]]}}
    answers = iter([_answer(None, route="hybrid"), RuntimeError("timeout")])

    def ask(question: str) -> dict[str, Any]:
        """Return the next answer, or raise it."""
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    rows = sql_gold_eval.run_local(gold, results, ask)
    assert [row["scores"]["execution_accuracy"] for row in rows] == [False, False]
    assert rows[0]["detail"] == "no table query ran (route hybrid)"
    assert "timeout" in rows[1]["output"]["error"]
    assert sql_gold_eval.summary_lines(rows)[0] == "EXECUTION ACCURACY: 0% (0/2)"


def test_dataset_item_carries_the_gold_query_and_rows() -> None:
    """Langfuse shows the question as input and the golden SQL and rows as expected output."""
    item = sql_gold_eval.dataset_item(GOLD_ITEM, {"columns": ["product"], "rows": [["Keyboard"]]})
    assert item["input"] == {"question": "Top product in South?"}
    assert item["expected_output"]["gold_sql"] == GOLD_ITEM["gold_sql"]
    assert item["expected_output"]["rows"] == [["Keyboard"]]
    assert item["metadata"] == {"question_id": "R04", "kind": "ranking"}


def test_a_gold_query_without_the_expected_values_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong golden query stops the eval instead of grading answers against it."""
    wrong = QueryResult(columns=["product"], rows=[("Tablet",)], truncated=False)
    monkeypatch.setattr(sql_gold_eval, "run_select", lambda *args: wrong)
    tables = SimpleNamespace(names=lambda: {"t": "ds.d_x"})
    with pytest.raises(sql_gold_eval.GoldError, match="lacks expected values"):
        sql_gold_eval._run_gold(Mock(), Mock(), tables, GOLD_ITEM, 50)
    right = QueryResult(columns=["product"], rows=[("Keyboard",)], truncated=False)
    monkeypatch.setattr(sql_gold_eval, "run_select", lambda *args: right)
    assert sql_gold_eval._run_gold(Mock(), Mock(), tables, GOLD_ITEM, 50)["rows"] == [["Keyboard"]]


def test_multistep_is_graded_on_the_numbers_in_its_final_answer() -> None:
    """A multistep answer matches when its final answer states every golden number."""
    expected = {"rows": [["AAPL", 391035000000], ["MSFT", 245122000000]]}
    output = {
        "route": "multistep", "rows": [[245122000000]],
        "answer": "Apple earned $391.0 billion and Microsoft $245.1 billion.",
    }
    scores = {s["name"]: s["value"] for s in sql_gold_eval.evaluate(output, expected)}
    assert scores["execution_accuracy"] is True
    assert scores["exact_result"] is False
    missing = {**output, "answer": "Apple earned $391.0 billion."}
    scores = {s["name"]: s["value"] for s in sql_gold_eval.evaluate(missing, expected)}
    assert scores["execution_accuracy"] is False
    single = {**output, "route": "sql"}
    assert sql_gold_eval.answer_has_gold_numbers(single, expected) is False
