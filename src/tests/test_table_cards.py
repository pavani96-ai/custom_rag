"""Table cards: what document search indexes for a table file instead of its rows."""

from types import SimpleNamespace
from typing import Any

from app.db.database import Db
from app.rag.structured.table_schema import table_cards

COLUMNS = [
    {"name": "ticker", "label": "ticker", "type": "text", "values": []},
    {"name": "region", "label": "region", "type": "text", "values": ["East", "West"]},
    {"name": "revenue", "label": "revenue", "type": "numeric", "values": []},
]
STORED = "d_6f1cbbdac7fc5c1a8f23552e57424503"
TICKERS = [f"T{i:03d}" for i in range(40)]


class CardCursor:
    """Answers the card queries by their text: sheets, child tables, sample rows, key values."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        """Share the connection's statement log."""
        self.log = log
        self.rows: list[tuple[Any, ...]] = []
        self.description: list[SimpleNamespace] = []

    def __enter__(self) -> "CardCursor":
        """Return self so the cursor works as a context manager."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    def execute(self, statement: Any, params: Any = None) -> None:
        """Record the statement and load the rows it would return."""
        text = statement if isinstance(statement, str) else statement.as_string(None)
        self.log.append((text, params))
        self.description = []
        if "FROM dataset_tables" in text:
            names = ["id", "sheet_name", "table_name", "row_count", "columns"]
            self.description = [SimpleNamespace(name=name) for name in names]
            self.rows = [("ds-1", "annual", STORED, 5575, COLUMNS)]
        elif "dataset_child_tables" in text:
            self.rows = []
        elif "DISTINCT" in text:
            self.rows = [(value,) for value in TICKERS[: params[0]]]
        else:
            self.rows = [(1, "AAPL", "West", 383285000000), (2, "MSFT", "East", None)]

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Return the loaded rows."""
        return self.rows

    def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        """Return up to size loaded rows."""
        return self.rows[:size]


class CardConnection:
    """A connection whose cursors share one statement log."""

    def __init__(self) -> None:
        """Start an empty statement log."""
        self.log: list[tuple[str, Any]] = []

    def cursor(self) -> CardCursor:
        """Return a new cursor on the shared log."""
        return CardCursor(self.log)


def test_card_describes_the_table_and_lists_key_values_without_rows() -> None:
    """The card names the file and sheet, lists columns, values and samples, never the rows."""
    conn = CardConnection()
    db = Db(conn)  # type: ignore[arg-type]
    cards = table_cards(db, "doc-1", "annual_statements.csv", 40, 120)
    assert [card.sheet for card in cards] == ["annual"]
    texts = cards[0].texts
    header = "Table file annual_statements.csv, sheet annual: 5575 rows."
    assert all(text.startswith(header) for text in texts)
    joined = "\n".join(texts)
    assert "Table annual_statements:" in joined and "region (TEXT) values: 'East', 'West'" in joined
    assert "revenue (NUMERIC)" in joined
    assert "(1, 'AAPL', 'West', 383285000000)" in joined
    values = [text for text in texts if "Values of ticker:" in text]
    assert {v for text in values for v in text.split("\n", 1)[1].split(", ")} == set(TICKERS)
    assert all(len(text) <= 120 for text in texts)
    assert STORED not in joined and "doc-1" not in joined


def test_key_values_are_capped_and_only_for_varied_text_columns() -> None:
    """Only text columns too varied to list get a value run, read with the cap as a parameter."""
    conn = CardConnection()
    db = Db(conn)  # type: ignore[arg-type]
    cards = table_cards(db, "doc-1", "annual_statements.csv", 5, 800)
    distinct = [(text, params) for text, params in conn.log if "DISTINCT" in text]
    assert len(distinct) == 1 and '"ticker"' in distinct[0][0] and distinct[0][1] == (5,)
    assert cards[0].texts[-1].endswith("T000, T001, T002, T003, T004")
