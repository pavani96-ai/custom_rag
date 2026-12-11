"""Tests for the paper and citation tools (search_arxiv, get_paper, ingest_paper, ingest_status,
check_citations): local mesh over a fake arXiv and registry; two also go through the MCP service.
"""

from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest
from agent_arxiv_fixtures import entry, feed
from agent_fixtures import COLLECTION_ID
from test_agent_arxiv_client import FakeClock, client_for
from test_agent_discovery import SearchArxiv, listing, open_in
from test_agent_ingestion import FakeRegistry, paper
from test_agent_rag_client import Recorder
from test_agent_research import ScriptedLlm
from test_agent_workers import BUDGET, search_rag, worker_services

from agents.llm.prompts import CATEGORY_OUT_OF_SCOPE, PAPER_OUT_OF_SCOPE
from agents.papers.arxiv.models import ArxivPaper, split_ref
from agents.papers.discovery import Discovery
from agents.retrieval.models import Passage
from agents.supervisor.graph import citation
from agents.supervisor.state import CitedAnswer
from agents.workers import contracts
from agents.workers.runtime import LocalMesh
from agents.workers.services.discovery import DiscoveryWorker
from agents.workers.services.ingestion import IngestionWorker
from agents.workers.services.synthesizer import SynthesizerWorker
from agents.workers.transport.mcp_client import RemoteMesh
from app.config.settings import Settings

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)


def mesh_over(settings: Settings, arxiv: SearchArxiv, registry: FakeRegistry) -> LocalMesh:
    """A local mesh with the discovery, ingestion, and synthesizer workers over the fakes."""
    discovery = Discovery(arxiv, open_in(registry))
    mesh = LocalMesh()
    mesh.register(DiscoveryWorker(discovery, ScriptedLlm(), settings, mesh).skills())
    mesh.register(IngestionWorker(discovery, settings, mesh).skills())
    mesh.register(listing([]))
    mesh.register(SynthesizerWorker(ScriptedLlm(), settings).skills())
    return mesh


def other_paper(category: str) -> ArxivPaper:
    """Return a paper whose primary category is the given one."""
    return paper("2411.00009").model_copy(update={"primary_category": category})


def test_a_reference_splits_into_id_and_version() -> None:
    """A trailing vN is the version; old-style IDs and bare IDs have none."""
    assert split_ref("2411.01234v2") == ("2411.01234", 2)
    assert split_ref("2411.01234") == ("2411.01234", None)
    assert split_ref("hep-th/9901001") == ("hep-th/9901001", None)
    assert split_ref("hep-th/9901001v3") == ("hep-th/9901001", 3)


async def test_search_arxiv_stays_inside_the_configured_categories(
    agent_settings: Settings,
) -> None:
    """A category in scope narrows the search; one outside it is refused, not widened."""
    since = datetime(2026, 12, 1, tzinfo=UTC)
    arxiv = SearchArxiv([paper("2411.00001")])
    mesh = mesh_over(agent_settings, arxiv, FakeRegistry(set()))

    wide = await mesh.call(
        contracts.SEARCH_ARXIV, contracts.SearchArxivTask(budget=BUDGET, query="crag", limit=4)
    )
    narrow = await mesh.call(
        contracts.SEARCH_ARXIV,
        contracts.SearchArxivTask(budget=BUDGET, query="crag", category="cs.CL", since=since),
    )
    refused = await mesh.call(
        contracts.SEARCH_ARXIV,
        contracts.SearchArxivTask(budget=BUDGET, query="crag", category="cs.CR"),
    )

    assert [p.arxiv_id for p in wide.papers] == ["2411.00001"] and narrow.papers == wide.papers
    assert arxiv.searches == [("crag", ["cs.CL"], 4), ("crag", ["cs.CL"], 10)]
    assert arxiv.since == [None, since]
    assert refused.papers == [] and refused.note == CATEGORY_OUT_OF_SCOPE
    assert len(arxiv.searches) == 2  # the refused one never reached arXiv


async def test_get_paper_passes_the_version_and_reports_an_unknown_paper(
    agent_settings: Settings,
) -> None:
    """A bare ID asks for the latest version, vN for that version; an unknown ID gives None."""
    arxiv = SearchArxiv([paper("2411.00001")])
    mesh = mesh_over(agent_settings, arxiv, FakeRegistry(set()))
    found = await mesh.call(
        contracts.GET_PAPER, contracts.GetPaperTask(budget=BUDGET, arxiv_id="2411.00001v2")
    )
    await mesh.call(
        contracts.GET_PAPER, contracts.GetPaperTask(budget=BUDGET, arxiv_id="2411.00001")
    )
    unknown = await mesh.call(
        contracts.GET_PAPER, contracts.GetPaperTask(budget=BUDGET, arxiv_id="2499.99999")
    )
    assert found.paper is not None and unknown.paper is None
    assert arxiv.lookups == [("2411.00001", 2), ("2411.00001", None), ("2499.99999", None)]
    with pytest.raises(ValueError):
        contracts.GetPaperTask(budget=BUDGET, arxiv_id="2411.00001 OR all:x")


async def test_ingest_paper_queues_once_and_says_why_it_did_not(
    agent_settings: Settings,
) -> None:
    """Each outcome: queued, already held, unknown, outside the categories, or over the cap."""
    settings = agent_settings.model_copy(update={"agent_max_queued_per_day": 2})
    cases = [
        ("2411.00001", [paper("2411.00001")], FakeRegistry(set()), "queued"),
        ("2411.00001", [paper("2411.00001")], FakeRegistry({("2411.00001", 1)}), "already_held"),
        ("2499.99999", [], FakeRegistry(set()), "not_found"),
        ("2411.00009", [other_paper("cs.CR")], FakeRegistry(set()), "out_of_scope"),
        ("2411.00001", [paper("2411.00001")], FakeRegistry(set(), queued_today=2), "cap_reached"),
    ]
    for arxiv_id, hits, registry, outcome in cases:
        mesh = mesh_over(settings, SearchArxiv(hits), registry)
        task = contracts.IngestPaperTask(budget=BUDGET, collection_id=COLLECTION, arxiv_id=arxiv_id)
        report = await mesh.call(contracts.INGEST_PAPER, task)
        assert report.outcome == outcome, outcome
        assert len(registry.queued) == (1 if outcome == "queued" else 0), outcome
        if outcome == "out_of_scope":
            assert report.note == PAPER_OUT_OF_SCOPE


async def test_ingest_paper_queues_again_a_paper_whose_document_was_deleted(
    agent_settings: Settings,
) -> None:
    """ingest_paper reconciles first, so a deleted paper is no longer 'already held'."""
    registry = FakeRegistry({("2411.00001", 1)})

    async def forget(collection_id: object, document_ids: list[UUID]) -> int:
        """Behave like the real registry: the paper's document is not listed, so it is dropped."""
        registry.known = set()
        return 1

    registry.reconcile = forget  # type: ignore[method-assign]
    mesh = mesh_over(agent_settings, SearchArxiv([paper("2411.00001")]), registry)
    task = contracts.IngestPaperTask(
        budget=BUDGET, collection_id=COLLECTION, arxiv_id="2411.00001"
    )
    report = await mesh.call(contracts.INGEST_PAPER, task)
    assert report.outcome == "queued" and len(registry.queued) == 1


async def test_ingest_status_lists_the_versions_the_registry_holds(
    agent_settings: Settings,
) -> None:
    """Newest version first; naming a version narrows it; a paper never seen has no rows."""
    registry = FakeRegistry({("2411.00001", 1), ("2411.00001", 2)})
    mesh = mesh_over(agent_settings, SearchArxiv([]), registry)

    def ask(arxiv_id: str) -> contracts.IngestStatusTask:
        """Build the status task for the ID."""
        return contracts.IngestStatusTask(
            budget=BUDGET, collection_id=COLLECTION, arxiv_id=arxiv_id
        )

    both = await mesh.call(contracts.INGEST_STATUS, ask("2411.00001"))
    one = await mesh.call(contracts.INGEST_STATUS, ask("2411.00001v1"))
    none = await mesh.call(contracts.INGEST_STATUS, ask("2411.77777"))
    assert [r.version for r in both.records] == [2, 1] and both.records[0].status == "ingested"
    assert [r.version for r in one.records] == [1] and none.records == []


def passage(n: int) -> Passage:
    """Return passage n as the API sends it."""
    return Passage(
        chunk_id=UUID(f"00000000-0000-4000-8000-{n:012d}"),
        document_id=UUID("00000000-0000-4000-8000-00000000d0c1"),
        filename="arxiv_2411.00001v1.pdf", page=n, text=f"Text {n}.", score=0.5,
    )


async def test_check_citations_finds_each_kind_of_bad_citation(agent_settings: Settings) -> None:
    """A good answer is valid; each defect gives its own fixed problem text with the marker."""
    given = [passage(1), passage(2)]
    other = passage(3)
    mesh = mesh_over(agent_settings, SearchArxiv([]), FakeRegistry(set()))
    wrong_page = citation(2, given[1]).model_copy(update={"page": 99})
    cases = {
        "valid": (CitedAnswer(text="A [1][2]. B [1, 2].", citations=[
            citation(1, given[0]), citation(2, given[1])]), []),
        "no citation entry": (CitedAnswer(text="A [1][2].", citations=[citation(1, given[0])]),
                              ["Marker [2] has no citation entry."]),
        "not a given passage": (CitedAnswer(text="A [1].", citations=[citation(1, other)]),
                                ["Citation [1] is not one of the given passages."]),
        "mismatch": (CitedAnswer(text="A [2].", citations=[wrong_page]),
                     ["Citation [2] does not match the passage it names."]),
        "cites nothing": (CitedAnswer(text="No markers.", citations=[]),
                          ["The answer cites no passage."]),
    }
    for name, (answer, problems) in cases.items():
        report = await mesh.call(
            contracts.CHECK_CITATIONS,
            contracts.CheckTask(budget=BUDGET, answer=answer, passages=given),
        )
        assert report.problems == problems, name
        assert report.valid is (not problems) and report.cost_usd == 0.0, name


async def test_a_paper_tool_and_the_citation_check_work_over_mcp(
    agent_settings: Settings,
) -> None:
    """get_paper (discovery) and check_citations (synthesizer) are served as MCP tools."""
    discovery = Discovery(SearchArxiv([paper("2411.00001")]), open_in(FakeRegistry(set())))
    async with worker_services(
        agent_settings, search_rag([]), ScriptedLlm(), ScriptedLlm(), discovery
    ) as router:
        mesh = RemoteMesh(agent_settings, transport=router)
        found = await mesh.call(
            contracts.GET_PAPER, contracts.GetPaperTask(budget=BUDGET, arxiv_id="2411.00001")
        )
        answer = CitedAnswer(text="A [1].", citations=[citation(1, passage(1))])
        checked = await mesh.call(
            contracts.CHECK_CITATIONS,
            contracts.CheckTask(budget=BUDGET, answer=answer, passages=[passage(1)]),
        )
    assert found.paper is not None and found.paper.arxiv_id == "2411.00001"
    assert checked.valid and checked.problems == []


async def test_the_client_looks_a_paper_up_by_id_and_filters_by_date() -> None:
    """get_paper sends id_list (no search_query); `since` drops older papers after the request."""
    reply = feed(entry("2412.00001", 2, "2026-12-05"))
    arxiv = Recorder(httpx.Response(200, content=reply))
    client = client_for(arxiv, FakeClock())
    found = await client.get_paper("2412.00001")
    assert found is not None and found.version == 2
    params = arxiv.requests[0].url.params
    assert params["id_list"] == "2412.00001" and "search_query" not in params

    arxiv = Recorder(httpx.Response(200, content=reply))
    kept = await client_for(arxiv, FakeClock()).search_papers(
        "crag", ["cs.CL"], 5, since=datetime(2026, 12, 10, tzinfo=UTC)
    )
    assert kept == []
