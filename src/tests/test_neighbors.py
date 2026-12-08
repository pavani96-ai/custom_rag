"""Tests for neighbor chunks: placement around the best passages, the text cap, and no repeats."""

from typing import Any

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.retrieval import retrieval


def node(chunk_id: str, position: int, text: str = "text", score: float = 0.9) -> NodeWithScore:
    """A reranked node with the metadata the neighbor step reads."""
    metadata = {"source_document_id": "doc", "chunk_index": position}
    return NodeWithScore(node=TextNode(id_=chunk_id, text=text, metadata=metadata), score=score)


def source(position: int, text: str = "neighbor") -> dict[str, Any]:
    """One stored chunk as the chunk index returns it."""
    metadata = {"chunk_id": f"c{position}", "source_document_id": "doc", "chunk_index": position}
    return {"text": text, "metadata": metadata}


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch, fake_search_client: Any) -> list[list[int]]:
    """Serve chunks 0 to 9 from a fake index and record each position request."""
    requests: list[list[int]] = []

    def load(client: Any, document_id: str, positions: list[int], settings: Settings) -> list:
        requests.append(positions)
        return [source(p) for p in positions if 0 <= p <= 9]

    monkeypatch.setattr(retrieval, "load_neighbors", load)
    monkeypatch.setattr(retrieval, "search_client", fake_search_client(object()))
    return requests


def ids(nodes: list[NodeWithScore]) -> list[str]:
    """The node IDs, in order."""
    return [match.node.node_id for match in nodes]


def test_neighbors_sit_before_and_after_their_passage(stored: list) -> None:
    """The chunk before and the chunk after come with the passage, in document order."""
    result = retrieval.NeighborPostprocessor(settings=Settings()).postprocess_nodes([node("c5", 5)])
    assert ids(result) == ["c4", "c5", "c6"]
    assert stored == [[4, 6]]


def test_a_chunk_already_in_the_results_is_not_added_twice(stored: list) -> None:
    """Passages 5 and 6 are adjacent: each is fetched only for its missing side."""
    result = retrieval.NeighborPostprocessor(settings=Settings()).postprocess_nodes(
        [node("c5", 5), node("c6", 6)]
    )
    assert ids(result) == ["c4", "c5", "c6", "c7"]
    assert len(set(ids(result))) == 4


def test_only_the_top_passages_get_neighbors(stored: list) -> None:
    """With NEIGHBOR_TOP_N=1 the second passage stays alone."""
    settings = Settings(neighbor_top_n=1)
    result = retrieval.NeighborPostprocessor(settings=settings).postprocess_nodes(
        [node("c2", 2), node("c8", 8)]
    )
    assert ids(result) == ["c1", "c2", "c3", "c8"]


def test_a_long_passage_gets_no_neighbors(stored: list) -> None:
    """A passage of NEIGHBOR_MAX_PASSAGE_CHARS or more holds its context; a short one still
    gets its neighbors (2026-12-08 chunking test: Docling chunks without neighbors, 68 of 74)."""
    settings = Settings(neighbor_max_passage_chars=1000)
    result = retrieval.NeighborPostprocessor(settings=settings).postprocess_nodes(
        [node("c2", 2, text="x" * 1000), node("c8", 8)]
    )
    assert ids(result) == ["c2", "c7", "c8", "c9"]
    assert stored == [[7, 9]]


def test_no_fetch_when_every_top_passage_is_long(stored: list) -> None:
    """Long Docling chunks alone make no neighbor query at all."""
    settings = Settings(neighbor_max_passage_chars=1000)
    nodes = [node("c2", 2, text="x" * 1500), node("c8", 8, text="y" * 2000)]
    assert ids(retrieval.NeighborPostprocessor(settings=settings).postprocess_nodes(nodes)) == [
        "c2", "c8",
    ]
    assert stored == []


def test_neighbors_are_tagged_with_their_passage_and_have_no_cap(stored: list) -> None:
    """Each neighbor names its passage; the text cap is applied later, by the budget."""
    settings = Settings(answer_context_max_chars=1000)
    parent = node("c5", 5, text="x" * 995)
    result = retrieval.NeighborPostprocessor(settings=settings).postprocess_nodes([parent])
    assert ids(result) == ["c4", "c5", "c6"]
    assert [m.node.metadata.get(retrieval.NEIGHBOR_OF) for m in result] == ["c5", None, "c5"]


def test_a_wider_window_overrides_neighbor_chunks(stored: list) -> None:
    """A multihop caller passes window=2: two chunks on each side, in document order."""
    processor = retrieval.NeighborPostprocessor(settings=Settings(neighbor_chunks=1), window=2)
    assert ids(processor.postprocess_nodes([node("c5", 5)])) == ["c3", "c4", "c5", "c6", "c7"]


def test_window_zero_makes_no_request(stored: list) -> None:
    """NEIGHBOR_CHUNKS=0 returns the nodes unchanged and never touches the index."""
    settings = Settings(neighbor_chunks=0)
    result = retrieval.NeighborPostprocessor(settings=settings).postprocess_nodes([node("c5", 5)])
    assert ids(result) == ["c5"] and stored == []
