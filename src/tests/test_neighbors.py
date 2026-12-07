"""Tests for neighbor chunks: placement around the best passages, the text cap, and no repeats."""

from typing import Any

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.retrieval import neighbors


def node(chunk_id: str, position: int, text: str = "text", score: float = 0.9) -> NodeWithScore:
    """A reranked node with the metadata the neighbor step reads."""
    metadata = {"source_document_id": "doc", "chunk_index": position}
    return NodeWithScore(node=TextNode(id_=chunk_id, text=text, metadata=metadata), score=score)


def source(position: int, text: str = "neighbor") -> dict[str, Any]:
    """One stored chunk as the chunk index returns it."""
    metadata = {"chunk_id": f"c{position}", "source_document_id": "doc", "chunk_index": position}
    return {"text": text, "metadata": metadata}


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Serve chunks 0 to 9 from a fake index and record each position request."""
    requests: list[list[int]] = []

    def load(client: Any, document_id: str, positions: list[int], settings: Settings) -> list:
        requests.append(positions)
        return [source(p) for p in positions if 0 <= p <= 9]

    monkeypatch.setattr(neighbors, "load_neighbors", load)
    monkeypatch.setattr(
        neighbors, "OpenSearch", lambda **kwargs: type("C", (), {"close": lambda self: None})()
    )
    return requests


def ids(nodes: list[NodeWithScore]) -> list[str]:
    """The node IDs, in order."""
    return [match.node.node_id for match in nodes]


def test_neighbors_sit_before_and_after_their_passage(stored: list) -> None:
    """The chunk before and the chunk after come with the passage, in document order."""
    result = neighbors.NeighborPostprocessor(settings=Settings()).postprocess_nodes([node("c5", 5)])
    assert ids(result) == ["c4", "c5", "c6"]
    assert stored == [[4, 6]]


def test_a_chunk_already_in_the_results_is_not_added_twice(stored: list) -> None:
    """Passages 5 and 6 are adjacent: each is fetched only for its missing side."""
    result = neighbors.NeighborPostprocessor(settings=Settings()).postprocess_nodes(
        [node("c5", 5), node("c6", 6)]
    )
    assert ids(result) == ["c4", "c5", "c6", "c7"]
    assert len(set(ids(result))) == 4


def test_only_the_top_passages_get_neighbors(stored: list) -> None:
    """With NEIGHBOR_TOP_N=1 the second passage stays alone."""
    settings = Settings(neighbor_top_n=1)
    result = neighbors.NeighborPostprocessor(settings=settings).postprocess_nodes(
        [node("c2", 2), node("c8", 8)]
    )
    assert ids(result) == ["c1", "c2", "c3", "c8"]


def test_neighbors_stop_at_the_text_cap(stored: list) -> None:
    """Neighbors are skipped when they would pass ANSWER_CONTEXT_MAX_CHARS."""
    settings = Settings(answer_context_max_chars=1000)
    parent = node("c5", 5, text="x" * 995)
    result = neighbors.NeighborPostprocessor(settings=settings).postprocess_nodes([parent])
    assert ids(result) == ["c5"]


def test_window_zero_makes_no_request(stored: list) -> None:
    """NEIGHBOR_CHUNKS=0 returns the nodes unchanged and never touches the index."""
    settings = Settings(neighbor_chunks=0)
    result = neighbors.NeighborPostprocessor(settings=settings).postprocess_nodes([node("c5", 5)])
    assert ids(result) == ["c5"] and stored == []
