"""Tests for the ingestion worker over a mocked RAG and a fake arXiv client."""

from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest
from agent_fixtures import COLLECTION_ID

from agents.exceptions import ArxivError
from agents.interfaces import ingest_cli
from agents.papers import pending
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.ingestion import ingest_paper, ingest_papers
from agents.papers.schemas import IngestOutcome, PaperRecord
from agents.retrieval.factory import build_rag_client
from app.config.settings import Settings

pytestmark = pytest.mark.anyio

COLLECTION = UUID(COLLECTION_ID)
DOCUMENT = "00000000-0000-4000-8000-0000000000d1"
JOB = "00000000-0000-4000-8000-0000000000e1"
UPLOAD_ID = "a" * 64


def paper(arxiv_id: str = "2411.01234") -> ArxivPaper:
    """Return one paper, version 1."""
    now = datetime(2026, 12, 1, tzinfo=UTC)
    return ArxivPaper(
        arxiv_id=arxiv_id, version=1, title="A Paper", published=now, updated=now,
        primary_category="cs.CL",
    )


class FakeArxiv:
    """An arXiv client that serves PDF bytes, except for the IDs it is told to fail."""

    def __init__(self, broken: set[str] | None = None) -> None:
        """Remember which papers fail to download and which were asked for."""
        self.broken = broken or set()
        self.downloaded: list[str] = []

    async def download_pdf(self, wanted: ArxivPaper) -> bytes:
        """Return PDF bytes, or raise ArxivError for a broken paper."""
        if wanted.arxiv_id in self.broken:
            raise ArxivError("arXiv PDF download returned status 404")
        self.downloaded.append(wanted.arxiv_id)
        return b"%PDF-1.7 test"


class FakeRag:
    """A mock RAG: uploads are stored, ingests are queued (or duplicates), jobs follow a script."""

    def __init__(self, jobs: list[str], ingest_status: str = "queued") -> None:
        """Queue the job statuses to answer in order; the last one repeats."""
        self.jobs = jobs
        self.ingest_status = ingest_status
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one request by its path."""
        self.paths.append(request.url.path)
        if request.url.path.endswith("/uploads"):
            body = [{"filename": "x.pdf", "status": "stored", "upload_id": UPLOAD_ID}]
        elif request.url.path.endswith("/documents"):
            body = []
        elif request.url.path.endswith("/documents/ingest"):
            body = [{
                "document_id": DOCUMENT, "job_id": JOB, "filename": "x.pdf",
                "status": self.ingest_status,
            }]
        else:
            status = self.jobs.pop(0) if len(self.jobs) > 1 else self.jobs[0]
            error = "bad pdf" if status == "failed" else None
            body = {
                "job_id": JOB, "document_id": DOCUMENT, "status": status, "error_message": error,
            }
        return httpx.Response(200, json=body)


class Sleeps:
    """Records the waits between job checks instead of sleeping."""

    def __init__(self) -> None:
        """Start with no waits."""
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        """Record one wait."""
        self.waits.append(seconds)


def timing(settings: Settings, poll: float = 1.0, timeout: float = 3.0) -> Settings:
    """Return the settings with a short poll interval and timeout."""
    return settings.model_copy(
        update={"agent_ingest_poll_seconds": poll, "agent_ingest_timeout_seconds": timeout}
    )


async def run_one(
    settings: Settings, rag_handler: FakeRag, arxiv: FakeArxiv, sleeps: Sleeps
):
    """Ingest one paper through the mock RAG and return its outcome."""
    rag = build_rag_client(settings, transport=httpx.MockTransport(rag_handler))
    try:
        return await ingest_paper(rag, arxiv, COLLECTION, paper(), settings, "req-1", sleeps)
    finally:
        await rag.aclose()


async def test_a_paper_is_uploaded_queued_and_waited_for(agent_settings: Settings) -> None:
    """The job runs, then succeeds: one wait between the two checks, ids kept."""
    sleeps = Sleeps()
    handler = FakeRag(["running", "succeeded"])
    outcome = await run_one(timing(agent_settings), handler, FakeArxiv(), sleeps)
    assert outcome.status == "ingested"
    assert (str(outcome.document_id), str(outcome.job_id)) == (DOCUMENT, JOB)
    assert sleeps.waits == [1.0]
    assert [p.rsplit("/", 1)[-1] for p in handler.paths[:2]] == ["uploads", "ingest"]


async def test_a_duplicate_is_not_waited_for(agent_settings: Settings) -> None:
    """The RAG already holds the same bytes: no job is checked."""
    handler = FakeRag(["running"], ingest_status="duplicate")
    outcome = await run_one(timing(agent_settings), handler, FakeArxiv(), Sleeps())
    assert outcome.status == "duplicate"
    assert not any("/jobs/" in path for path in handler.paths)


async def test_a_failed_job_and_a_timeout_are_reported(agent_settings: Settings) -> None:
    """A failed job carries the RAG's message; a job that never ends times out after 3 checks."""
    failed = await run_one(
        timing(agent_settings), FakeRag(["failed"]), FakeArxiv(), Sleeps()
    )
    assert (failed.status, failed.error) == ("failed", "bad pdf")
    sleeps = Sleeps()
    stuck = await run_one(timing(agent_settings), FakeRag(["running"]), FakeArxiv(), sleeps)
    assert stuck.status == "timeout" and "3 s" in (stuck.error or "")
    assert sleeps.waits == [1.0, 1.0, 1.0]


async def test_a_broken_download_does_not_stop_the_next_paper(agent_settings: Settings) -> None:
    """The first paper fails at arXiv and never reaches the RAG; the second is ingested."""
    settings = timing(agent_settings)
    handler = FakeRag(["succeeded"])
    arxiv = FakeArxiv(broken={"2411.00001"})
    rag = build_rag_client(settings, transport=httpx.MockTransport(handler))
    try:
        outcomes = await ingest_papers(
            rag, arxiv, COLLECTION, [paper("2411.00001"), paper("2411.00002")], settings, "req-1",
            Sleeps(),
        )
    finally:
        await rag.aclose()
    assert [(o.arxiv_id, o.status) for o in outcomes] == [
        ("2411.00001", "failed"), ("2411.00002", "ingested"),
    ]
    assert outcomes[0].error == "arXiv PDF download returned status 404"
    assert arxiv.downloaded == ["2411.00002"]


async def test_a_refused_upload_is_a_failed_paper(agent_settings: Settings) -> None:
    """The RAG answers 413 with its own message; the paper fails with that message."""
    def refuse(request: httpx.Request) -> httpx.Response:
        """Refuse every request as too large."""
        return httpx.Response(413, json={"detail": "File is too large."})

    settings = timing(agent_settings)
    rag = build_rag_client(settings, transport=httpx.MockTransport(refuse))
    try:
        outcome = await ingest_paper(
            rag, FakeArxiv(), COLLECTION, paper(), settings, "req-1", Sleeps()
        )
    finally:
        await rag.aclose()
    assert outcome.status == "failed" and "File is too large." in (outcome.error or "")


class ListingArxiv(FakeArxiv):
    """An arXiv client that also lists papers, and records what the command asked for."""

    def __init__(self) -> None:
        """Start with nothing asked."""
        super().__init__()
        self.asked: tuple[str, int] | None = None

    async def recent_papers(self, category: str, since: datetime, limit: int) -> list[ArxivPaper]:
        """Return two papers, cut to the limit, and remember the query."""
        self.asked = (category, limit)
        return [paper("2411.00001"), paper("2411.00002")][:limit]

    async def aclose(self) -> None:
        """Close nothing."""


class FakeRegistry:
    """A registry in memory: it knows some held pairs, keeps what is queued and recorded."""

    def __init__(self, known: set[tuple[str, int]], queued_today: int = 0) -> None:
        """Start with the pairs the registry already holds and the queue count of today."""
        self.known = known
        self.today = queued_today
        self.queued: list[ArxivPaper] = []
        self.claimable: list[tuple[UUID, ArxivPaper]] = []
        self.claims: list[tuple[int, float]] = []
        self.recorded: list[IngestOutcome] = []
        self.reconciled: list[list[UUID]] = []

    async def connect(self, settings: Settings) -> "FakeRegistry":
        """Stand in for PaperRegistry.connect."""
        return self

    async def __aenter__(self) -> "FakeRegistry":
        """Return the registry."""
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close nothing."""

    async def held(self, collection_id: object) -> set[tuple[str, int]]:
        """Return the pairs already ingested or queued."""
        return self.known | {(paper.arxiv_id, paper.version) for paper in self.queued}

    async def status_of(
        self, arxiv_id: str, collection_id: object, version: int | None
    ) -> list[PaperRecord]:
        """Return a row per held version of the paper (`known` ingested, `queued` queued)."""
        rows = [PaperRecord(arxiv_id=a, version=v, status="ingested") for a, v in self.known]
        rows += [
            PaperRecord(arxiv_id=p.arxiv_id, version=p.version, status="queued")
            for p in self.queued
        ]
        wanted = [r for r in rows if r.arxiv_id == arxiv_id and version in (None, r.version)]
        return sorted(wanted, key=lambda r: -r.version)

    async def reconcile(self, collection_id: object, document_ids: list[UUID]) -> int:
        """Record the document IDs the RAG listed."""
        self.reconciled.append(document_ids)
        return 0

    async def held_count(self, collection_id: object) -> int:
        """Return how many papers the collection holds."""
        return len(await self.held(collection_id))

    async def queued_today(self) -> int:
        """Return the papers questions queued today."""
        return self.today + len(self.queued)

    async def queue(self, papers: list[ArxivPaper], collection_id: object) -> list[ArxivPaper]:
        """Keep the papers as queued and return them."""
        self.queued.extend(papers)
        return papers

    async def claim(self, limit: int, stale_seconds: float) -> list[tuple[UUID, ArxivPaper]]:
        """Return up to `limit` claimable papers, once."""
        self.claims.append((limit, stale_seconds))
        taken, self.claimable = self.claimable[:limit], self.claimable[limit:]
        return taken

    async def record(self, outcomes: list[IngestOutcome], collection_id: object) -> None:
        """Keep the outcomes."""
        self.recorded.extend(outcomes)


async def test_the_ingest_command_skips_known_papers_and_records_the_rest(
    monkeypatch: pytest.MonkeyPatch, agent_settings: Settings
) -> None:
    """A paper already in the registry is not fetched again; new outcomes are recorded."""
    registry = FakeRegistry({("2411.00001", 1)})
    arxiv = ListingArxiv()
    transport = httpx.MockTransport(FakeRag(["succeeded"]))
    monkeypatch.setattr(ingest_cli, "build_arxiv_client", lambda settings: arxiv)
    monkeypatch.setattr(
        ingest_cli, "build_rag_client", lambda settings: build_rag_client(settings, transport)
    )
    monkeypatch.setattr(ingest_cli, "PaperRegistry", registry)
    outcomes = await ingest_cli.run(
        COLLECTION, "cs.CL", datetime(2026, 11, 1, tzinfo=UTC), 5, timing(agent_settings)
    )
    assert [o.arxiv_id for o in outcomes] == ["2411.00002"]
    assert registry.recorded == outcomes
    assert registry.reconciled == [[]]


async def test_the_ingest_command_ingests_what_arxiv_lists(
    monkeypatch: pytest.MonkeyPatch, agent_settings: Settings
) -> None:
    """The command lists the category, caps it at the limit, and ingests each paper."""
    arxiv = ListingArxiv()
    monkeypatch.setattr(ingest_cli, "PaperRegistry", FakeRegistry(set()))
    handler = FakeRag(["succeeded"])
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ingest_cli, "build_arxiv_client", lambda settings: arxiv)
    monkeypatch.setattr(
        ingest_cli, "build_rag_client", lambda settings: build_rag_client(settings, transport)
    )
    outcomes = await ingest_cli.run(
        COLLECTION, "cs.CL", datetime(2026, 11, 1, tzinfo=UTC), 1, timing(agent_settings)
    )
    assert arxiv.asked == ("cs.CL", 1)
    assert [(o.arxiv_id, o.status) for o in outcomes] == [("2411.00001", "ingested")]


async def test_the_ingest_task_claims_queued_papers_and_records_each_outcome(
    monkeypatch: pytest.MonkeyPatch, agent_settings: Settings
) -> None:
    """Papers a question queued are claimed up to the cap, ingested, and recorded."""
    registry = FakeRegistry(set())
    registry.claimable = [(COLLECTION, paper("2411.00001")), (COLLECTION, paper("2411.00002"))]
    settings = timing(agent_settings).model_copy(update={"agent_max_new_papers": 1})
    transport = httpx.MockTransport(FakeRag(["succeeded"]))
    monkeypatch.setattr(pending, "build_arxiv_client", lambda settings: ListingArxiv())
    monkeypatch.setattr(
        pending, "build_rag_client", lambda settings: build_rag_client(settings, transport)
    )
    monkeypatch.setattr(pending, "PaperRegistry", registry)
    outcomes = await pending.ingest_pending(settings)

    assert [(o.arxiv_id, o.status) for o in outcomes] == [("2411.00001", "ingested")]
    assert registry.recorded == outcomes
    assert registry.claims == [(1, settings.agent_queue_stale_seconds)]


async def test_the_ingest_task_does_nothing_when_nothing_is_queued(
    monkeypatch: pytest.MonkeyPatch, agent_settings: Settings
) -> None:
    """With no queued paper no client is built and nothing is recorded."""
    registry = FakeRegistry(set())

    def no_client(settings: Settings) -> None:
        """Fail the test: an empty queue must not reach arXiv or the RAG."""
        raise AssertionError("a client was built for an empty queue")

    monkeypatch.setattr(pending, "build_arxiv_client", no_client)
    monkeypatch.setattr(pending, "build_rag_client", no_client)
    monkeypatch.setattr(pending, "PaperRegistry", registry)
    assert await pending.ingest_pending(agent_settings) == []
    assert registry.recorded == []


def test_claimed_papers_are_grouped_by_collection_in_order() -> None:
    """One ingest call per collection, each keeping the claim order."""
    other = UUID("00000000-0000-4000-8000-0000000000c2")
    claimed = [(COLLECTION, paper("2411.00001")), (other, paper("2411.00002")),
               (COLLECTION, paper("2411.00003"))]
    groups = pending.by_collection(claimed)
    assert [p.arxiv_id for p in groups[COLLECTION]] == ["2411.00001", "2411.00003"]
    assert [p.arxiv_id for p in groups[other]] == ["2411.00002"]
