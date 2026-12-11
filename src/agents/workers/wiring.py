"""Put the workers together: in one process (local) or as one service each (remote).

`build_local_mesh` makes the five workers as plain objects that call each other directly; the
CLI, the evals, and the tests use it. `build_mesh` picks local or remote from AGENT_WORKERS for
the gateway and the CLI. `build_worker` makes one worker's skills and clients for a service
(`agents/workers/serve.py`); there the grader reaches Discovery, and Discovery reaches Ingestion,
over A2A.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from agents.llm.factory import build_models
from agents.llm.schemas import ResearchModels
from agents.papers.discovery import Discovery, build_discovery, open_discovery
from agents.retrieval.client import RagClient
from agents.retrieval.factory import build_rag_client
from agents.workers.directory import DISCOVERY, GRADER, INGESTION, RETRIEVAL, SYNTHESIZER
from agents.workers.runtime import BoundSkill, Caller, LocalMesh
from agents.workers.services.discovery import DiscoveryWorker
from agents.workers.services.grader import GraderWorker
from agents.workers.services.ingestion import IngestionWorker
from agents.workers.services.retrieval import RetrievalWorker
from agents.workers.services.synthesizer import SynthesizerWorker
from agents.workers.transport.a2a_client import A2aPeers
from agents.workers.transport.mcp_client import RemoteMesh
from app.config.settings import Settings

Closer = Callable[[], Awaitable[None]]


@dataclass
class MeshSetup:
    """The caller the supervisor uses, whether it may delegate to Discovery, and what to close."""

    mesh: Caller
    can_discover: bool
    closers: list[Closer] = field(default_factory=list)

    async def aclose(self) -> None:
        """Close every client this setup opened."""
        for close in self.closers:
            await close()


def build_local_mesh(
    rag: RagClient, settings: Settings, models: ResearchModels, discovery: Discovery | None
) -> LocalMesh:
    """Return a mesh whose five workers run in this process (no discovery: no Discovery worker)."""
    mesh = LocalMesh()
    mesh.register(RetrievalWorker(rag).skills())
    mesh.register(GraderWorker(models.grader, settings, mesh if discovery else None).skills())
    mesh.register(SynthesizerWorker(models.writer, settings).skills())
    if discovery is not None:
        mesh.register(DiscoveryWorker(discovery, models.grader, settings, mesh).skills())
        mesh.register(IngestionWorker(discovery, settings, mesh).skills())
    return mesh


def build_mesh(settings: Settings) -> MeshSetup:
    """Return the worker services (AGENT_WORKERS=remote) or the in-process workers (local)."""
    if settings.agent_workers == "remote":
        return MeshSetup(RemoteMesh(settings), settings.agent_max_discoveries > 0)
    rag = build_rag_client(settings)
    discovery = build_discovery(settings)
    closers: list[Closer] = [rag.aclose]
    if discovery is not None:
        closers.append(discovery.aclose)
    mesh = build_local_mesh(rag, settings, build_models(settings), discovery)
    return MeshSetup(mesh, discovery is not None, closers)


def build_worker(name: str, settings: Settings) -> tuple[list[BoundSkill], list[Closer]]:
    """Return one worker service's skills and the clients to close when it stops."""
    if name == RETRIEVAL:
        rag = build_rag_client(settings)
        return RetrievalWorker(rag).skills(), [rag.aclose]
    if name == GRADER:
        grader = GraderWorker(build_models(settings).grader, settings, A2aPeers(settings))
        return grader.skills(), []
    if name == SYNTHESIZER:
        return SynthesizerWorker(build_models(settings).writer, settings).skills(), []
    if name == DISCOVERY:
        discovery = open_discovery(settings)
        worker = DiscoveryWorker(
            discovery, build_models(settings).grader, settings, A2aPeers(settings)
        )
        return worker.skills(), [discovery.aclose]
    if name == INGESTION:
        discovery = open_discovery(settings)
        return (
            IngestionWorker(discovery, settings, A2aPeers(settings)).skills(),
            [discovery.aclose],
        )
    raise ValueError(f"Unknown worker {name!r}.")
