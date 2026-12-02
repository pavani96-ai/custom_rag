"""Tests for PandasQueryEngine answers over a dataset frame. The LLM is a fake; no provider call."""

from decimal import Decimal
from unittest.mock import Mock
from uuid import uuid4

import pandas as pd
import pytest

from app.config.settings import Settings
from app.rag.structured import query


class ScriptedLLM:
    """Returns the scripted replies in order: first the Python code, then the answer text."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def predict(self, prompt: object, **_kwargs: object) -> str:
        """Record the call and return the next scripted reply."""
        self.prompts.append(str(prompt))
        return self.replies.pop(0)


class FakeCursor:
    """Returns one canned row for the dataset lookup, or nothing."""

    def __init__(self, row: tuple | None) -> None:
        self.row = row
        self.executed: list[str] = []

    def __enter__(self) -> "FakeCursor":
        """Return self so the cursor works as a context manager."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    def execute(self, statement: object, params: object = None) -> None:
        """Record the statement. The lookup is parameterized, so the text is not built here."""
        self.executed.append(str(statement))

    def fetchone(self) -> tuple | None:
        """Return the canned row."""
        return self.row


class FakeConnection:
    """Hands out one FakeCursor for every cursor() call."""

    def __init__(self, row: tuple | None) -> None:
        self.cursor_obj = FakeCursor(row)

    def cursor(self) -> FakeCursor:
        """Return the shared fake cursor."""
        return self.cursor_obj


def sales_frame() -> pd.DataFrame:
    """A small typed frame: two numeric rows and one text column."""
    return pd.DataFrame({"amount": [Decimal("10.50"), Decimal("4.50")], "item": ["pen", "ink"]})


def test_ask_dataset_runs_generated_code_and_returns_answer() -> None:
    """The model's code runs against the frame, and its answer text comes back with the code."""
    llm = ScriptedLLM(["df['amount'].sum()", "The total is 15.00."])
    result = query.ask_dataset(llm=llm, frame=sales_frame(), question="Total?", row_count=2)
    assert result.code == "df['amount'].sum()"
    assert result.answer == "The total is 15.00."
    assert result.row_count == 2
    assert len(llm.prompts) == 2


def test_answer_from_dataset_returns_none_for_table_outside_collection() -> None:
    """A table that is not registered in the collection is never read."""
    settings = Settings(readonly_database_url="postgresql://unused")
    conn = FakeConnection(row=None)
    result = query.answer_from_dataset(
        settings=settings,
        llm=ScriptedLLM([]),
        app_conn=conn,  # type: ignore[arg-type]
        collection_id=uuid4(),
        table_name="d_missing",
        question="Total?",
    )
    assert result is None


def test_readonly_connection_sets_read_only_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The query connection is opened read-only with a statement timeout."""
    captured: dict = {}

    def fake_connect(url: str, **kwargs: object) -> str:
        captured["url"] = url
        captured.update(kwargs)
        return "conn"

    monkeypatch.setattr(query.psycopg, "connect", fake_connect)
    settings = Settings(readonly_database_url="postgresql://reader@db/rag")
    assert query.readonly_connection(settings) == "conn"
    assert captured["url"] == "postgresql://reader@db/rag"
    assert "default_transaction_read_only=on" in captured["options"]
    assert f"statement_timeout={query.STATEMENT_TIMEOUT_MS}" in captured["options"]


def test_ask_dataset_returns_none_when_model_reports_not_found(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A NOT_FOUND reply means the table lacks the needed column or record, so no answer."""
    from app.rag.structured import query

    class FakeEngine:
        """Stand-in for PandasQueryEngine that returns the not-found marker."""

        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

        def query(self, question: str):  # type: ignore[no-untyped-def]
            """Return a response whose text is the marker and whose metadata is empty."""
            return FakeResponse()

    class FakeResponse:
        """Response object whose text is the not-found marker."""

        metadata: dict = {}

        def __str__(self) -> str:
            """Return the marker text."""
            return query.NOT_FOUND_MARKER

    monkeypatch.setattr(query, "PandasQueryEngine", FakeEngine)
    frame = pd.DataFrame({"id": [1, 2]})
    result = query.ask_dataset(llm=None, frame=frame, question="How many female?", row_count=2)
    assert result is None


def test_ask_dataset_logs_question_with_generated_code(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The structured_query log line carries the question text and the generated code."""
    from app.rag.structured import query

    class FakeResponse:
        """Response whose text is a plain answer."""

        metadata = {"pandas_instruction_str": "len(df)"}

        def __str__(self) -> str:
            """Return the answer text."""
            return "2"

    class FakeEngine:
        """Stand-in for PandasQueryEngine."""

        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

        def query(self, question: str):  # type: ignore[no-untyped-def]
            """Return the fake response."""
            return FakeResponse()

    logged = Mock()
    monkeypatch.setattr(query, "PandasQueryEngine", FakeEngine)
    monkeypatch.setattr(query, "logger", logged)
    frame = pd.DataFrame({"id": [1, 2]})
    result = query.ask_dataset(llm=None, frame=frame, question="How many rows?", row_count=2)
    assert result is not None and result.answer == "2"
    kwargs = logged.info.call_args.kwargs
    assert kwargs["question"] == "How many rows?"
    assert kwargs["code"] == "len(df)"
