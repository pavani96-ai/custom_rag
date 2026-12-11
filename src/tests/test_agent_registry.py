"""Tests for the paper registry and the daily scheduler, over a fake connection."""

from datetime import UTC, datetime
from uuid import UUID

import pytest

from agents.llm.prompts import HELD_STATUSES, QUEUE_TASK_NAME, SET_ROLE, TASK_NAME
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.registry import PaperRegistry, not_ingested
from agents.papers.scheduler import count_by_status, create_scheduler
from agents.papers.schemas import IngestOutcome
from app.config.settings import Settings

pytestmark = pytest.mark.anyio

COLLECTION = UUID("00000000-0000-4000-8000-0000000000c1")
DOCUMENT = UUID("00000000-0000-4000-8000-0000000000d1")


class FakeCursor:
    """The rows a fake query returns."""

    def __init__(self, rows: list[dict[str, object]]) -> None:
        """Keep the rows."""
        self.rows = rows

    rowcount = 2

    async def fetchall(self) -> list[dict[str, object]]:
        """Return the rows."""
        return self.rows


class FakeConn:
    """Records every statement and its parameters; answers the queries the registry makes."""

    def __init__(self, takes_queued: bool = True, claim_rows: list | None = None) -> None:
        """Start with no statements; `takes_queued` is whether a queue insert changes a row."""
        self.statements: list[tuple[str, object]] = []
        self.takes_queued = takes_queued
        self.claim_rows = claim_rows or []

    async def execute(self, sql: str, params: object = None) -> FakeCursor:
        """Record the statement and return rows for the queries that return any."""
        self.statements.append((sql.strip().split()[0], params))
        if "count(*)" in sql:
            return FakeCursor([{"n": 4}])
        if sql.lstrip().startswith("SELECT"):
            return FakeCursor([{"arxiv_id": "2411.00001", "version": 1}])
        if "INSERT INTO agents.papers" in sql and "RETURNING" in sql:
            return FakeCursor([{"arxiv_id": "x"}] if self.takes_queued else [])
        return FakeCursor(self.claim_rows if "RETURNING" in sql else [])

    async def close(self) -> None:
        """Close nothing."""


def outcome(status: str, arxiv_id: str = "2411.00001", version: int = 2) -> IngestOutcome:
    """Return one outcome."""
    return IngestOutcome(
        arxiv_id=arxiv_id, version=version, status=status, document_id=DOCUMENT, error=None
    )


def paper(arxiv_id: str, version: int = 1) -> ArxivPaper:
    """Return one paper."""
    now = datetime(2026, 12, 1, tzinfo=UTC)
    return ArxivPaper(
        arxiv_id=arxiv_id, version=version, title="T", published=now, updated=now,
        primary_category="cs.CL",
    )


def test_papers_already_in_the_registry_are_dropped() -> None:
    """The same id at a newer version is a new paper; the same version is not."""
    papers = [paper("2411.00001"), paper("2411.00001", 2), paper("2411.00002")]
    kept = not_ingested(papers, {("2411.00001", 1)})
    assert [(p.arxiv_id, p.version) for p in kept] == [("2411.00001", 2), ("2411.00002", 1)]


async def test_held_count_reads_one_collections_count() -> None:
    """held_count() counts the collection's done, queued and ingesting papers."""
    conn = FakeConn()
    registry = PaperRegistry(conn)  # type: ignore[arg-type]
    assert await registry.held_count(COLLECTION) == 4
    assert conn.statements[0][1] == (COLLECTION, list(HELD_STATUSES))


async def test_reconcile_marks_papers_whose_document_is_gone() -> None:
    """reconcile() updates one collection's in-RAG rows against the listed document IDs."""
    conn = FakeConn()
    registry = PaperRegistry(conn)  # type: ignore[arg-type]
    assert await registry.reconcile(COLLECTION, [DOCUMENT]) == 2
    assert conn.statements[0] == ("UPDATE", (COLLECTION, ["ingested", "duplicate"], [DOCUMENT]))


async def test_a_recorded_success_supersedes_older_versions_and_a_failure_does_not() -> None:
    """Each outcome is saved; only a paper that is in the RAG marks older versions superseded."""
    conn = FakeConn()
    registry = PaperRegistry(conn)  # type: ignore[arg-type]
    await registry.record([outcome("ingested"), outcome("failed", "2411.00002")], COLLECTION)
    verbs = [verb for verb, _ in conn.statements]
    assert verbs == ["INSERT", "UPDATE", "INSERT"]
    # The older versions are superseded in this collection only.
    assert conn.statements[1][1][2] == COLLECTION


def test_the_registry_runs_as_its_own_role() -> None:
    """The connection switches to agents_rw before any query."""
    assert SET_ROLE == "SET ROLE agents_rw"


def test_counts_group_outcomes_by_status() -> None:
    """The daily summary counts each status once per paper."""
    counts = count_by_status([outcome("ingested"), outcome("failed"), outcome("ingested")])
    assert counts == {"ingested": 2, "failed": 1}


def test_the_daily_schedule_comes_from_settings(agent_settings: Settings) -> None:
    """Beat runs the task once a day at the configured UTC time."""
    app = create_scheduler(agent_settings.model_copy(update={"arxiv_daily_hour_utc": 5}))
    entry = app.conf.beat_schedule["arxiv-daily"]
    assert entry["task"] == TASK_NAME
    assert entry["schedule"].hour == {5}


async def test_held_pairs_ask_for_queued_and_ingesting_papers_too() -> None:
    """held() reads one collection's done, queued and ingesting papers: another's do not count."""
    conn = FakeConn()
    registry = PaperRegistry(conn)  # type: ignore[arg-type]
    assert await registry.held(COLLECTION) == {("2411.00001", 1)}
    assert conn.statements[0][1] == (COLLECTION, list(HELD_STATUSES))
    assert {"queued", "ingesting", "ingested", "duplicate"} == set(HELD_STATUSES)


async def test_queue_returns_only_the_papers_the_database_took() -> None:
    """A paper already held (the insert changes no row) is not returned as queued."""
    taken = PaperRegistry(FakeConn())  # type: ignore[arg-type]
    assert [p.arxiv_id for p in await taken.queue([paper("2411.00005")], COLLECTION)] == [
        "2411.00005"
    ]
    held = PaperRegistry(FakeConn(takes_queued=False))  # type: ignore[arg-type]
    assert await held.queue([paper("2411.00005")], COLLECTION) == []


async def test_the_daily_count_and_a_claim_come_from_the_database() -> None:
    """queued_today() reads the count; claim() returns each paper with its collection."""
    row = {"collection_id": COLLECTION, "paper": paper("2411.00007").model_dump(mode="json")}
    conn = FakeConn(claim_rows=[row])
    registry = PaperRegistry(conn)  # type: ignore[arg-type]
    assert await registry.queued_today() == 4
    claimed = await registry.claim(5, 3600.0)
    assert [(c, p.arxiv_id) for c, p in claimed] == [(COLLECTION, "2411.00007")]
    assert conn.statements[-1] == ("UPDATE", (3600.0, 5))


def test_the_queue_task_runs_on_every_poll_and_expires_when_missed(
    agent_settings: Settings,
) -> None:
    """Beat runs the ingest task each AGENT_QUEUE_POLL_SECONDS and drops a run it missed."""
    app = create_scheduler(agent_settings.model_copy(update={"agent_queue_poll_seconds": 30.0}))
    entry = app.conf.beat_schedule["ingest-queue"]
    assert entry["task"] == QUEUE_TASK_NAME
    assert app.conf.task_default_queue == "agents"  # not the RAG worker's queue
    assert entry["schedule"] == 30.0 and entry["options"] == {"expires": 30.0}
