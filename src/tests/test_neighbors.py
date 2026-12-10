"""Tests for neighbor chunks: placement around the best passages, the text cap, and no repeats."""

from typing import Any

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.retrieval import retrieval
from app.rag.storage.chunk_store import AsyncChunkStore

pytestmark = pytest.mark.anyio


def node(chunk_id: str, position: int, text: str = "text", score: float = 0.9) -> NodeWithScore:
    """A reranked node with the metadata the neighbor step reads."""
    metadata = {"source_document_id": "doc", "chunk_index": position}
    return NodeWithScore(node=TextNode(id_=chunk_id, text=text, metadata=metadata), score=score)


class FakeStore(AsyncChunkStore):
    """Serves chunks 0 to 9 of one document and records each position request."""

    def __init__(self) -> None:
        """Start with no requests (no driver is opened)."""
        self.requests: list[list[int]] = []

    async def neighbors(self, document_id: str, positions: list[int]) -> list[dict[str, Any]]:
        """Return the stored chunks at the positions, as chunk maps."""
        self.requests.append(positions)
        return [
            {
                "id": f"c{p}", "text": "neighbor", "chunk_id": f"c{p}",
                "source_document_id": document_id, "chunk_index": p,
            }
            for p in positions if 0 <= p <= 9
        ]


@pytest.fixture
def store() -> FakeStore:
    """A fake chunk store holding chunks 0 to 9."""
    return FakeStore()


def postprocessor(store: FakeStore, settings: Settings | None = None, **kwargs: Any) -> Any:
    """The neighbor step over the fake store."""
    return retrieval.NeighborPostprocessor(settings=settings or Settings(), store=store, **kwargs)


def ids(nodes: list[NodeWithScore]) -> list[str]:
    """The node IDs, in order."""
    return [match.node.node_id for match in nodes]


async def test_neighbors_sit_before_and_after_their_passage(store: FakeStore) -> None:
    """The chunk before and the chunk after come with the passage, in document order."""
    result = await postprocessor(store).apostprocess_nodes([node("c5", 5)])
    assert ids(result) == ["c4", "c5", "c6"]
    assert store.requests == [[4, 6]]
