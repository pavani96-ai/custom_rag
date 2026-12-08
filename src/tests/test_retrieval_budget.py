"""Tests for the passage budget applied after reranking: minimum score and total characters."""

from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.retrieval.retrieval import NEIGHBOR_OF, _within_budget
from app.schema.models import Passage


def passage(text: str) -> Passage:
    """A passage with the given text."""
    return Passage(
        chunk_id="00000000-0000-0000-0000-000000000001",
        document_id="00000000-0000-0000-0000-000000000002", filename="f.txt", page=1, text=text,
        score=1.0,
    )


def ranked(texts_and_scores: list[tuple[str, float]]) -> tuple[list[NodeWithScore], dict]:
    """Reranked nodes (best first) and their passages by node ID."""
    nodes = [
        NodeWithScore(node=TextNode(id_=f"n{i}", text=text), score=score)
        for i, (text, score) in enumerate(texts_and_scores)
    ]
    return nodes, {f"n{i}": passage(text) for i, (text, _) in enumerate(texts_and_scores)}


def test_passages_stop_at_the_character_cap_but_the_best_one_is_always_kept() -> None:
    """The total text stays under the cap; a single long best passage is still sent."""
    nodes, by_id = ranked([("a" * 600, 0.9), ("b" * 600, 0.8), ("c" * 600, 0.7)])
    settings = Settings(answer_context_max_chars=1000)
    assert len(_within_budget(nodes, by_id, settings)) == 1
    settings = Settings(answer_context_max_chars=1300)
    assert len(_within_budget(nodes, by_id, settings)) == 2


def test_passages_under_the_minimum_score_are_dropped_after_the_first() -> None:
    """RERANK_MIN_SCORE removes weak hits; the best hit stays even when it is weak."""
    nodes, by_id = ranked([("a", 0.9), ("b", 0.2), ("c", 0.1)])
    assert len(_within_budget(nodes, by_id, Settings(rerank_min_score=0.5))) == 1
    nodes, by_id = ranked([("a", 0.3)])
    assert len(_within_budget(nodes, by_id, Settings(rerank_min_score=0.5))) == 1


def grouped(
    items: list[tuple[str, int, int, str | None, float]],
) -> tuple[list[NodeWithScore], dict]:
    """Nodes from (id, position, text length, passage it neighbors, score), in list order."""
    nodes, by_id = [], {}
    for node_id, position, size, parent, score in items:
        metadata: dict = {"chunk_index": position}
        if parent:
            metadata[NEIGHBOR_OF] = parent
        nodes.append(NodeWithScore(node=TextNode(id_=node_id, metadata=metadata), score=score))
        by_id[node_id] = passage("x" * size)
    return nodes, by_id


def kept_ids(nodes: list[NodeWithScore], by_id: dict, cap: int) -> list[str]:
    """The node IDs the budget keeps under a cap."""
    kept = _within_budget(nodes, by_id, Settings(answer_context_max_chars=cap))
    return [match.node.node_id for match in kept]


def test_a_passage_keeps_its_neighbors_ahead_of_lower_ranked_passages() -> None:
    """N025 (2026-12-08): the best passage's neighbors fit before the next passage is taken."""
    nodes, by_id = grouped([
        ("b4", 4, 300, "p5", 0.9), ("p5", 5, 300, None, 0.9), ("a6", 6, 300, "p5", 0.9),
        ("p9", 9, 300, None, 0.8),
    ])
    assert kept_ids(nodes, by_id, 1000) == ["b4", "p5", "a6"]
    assert kept_ids(nodes, by_id, 1200) == ["b4", "p5", "a6", "p9"]


def test_the_closest_neighbors_fit_first_and_document_order_is_kept() -> None:
    """With room for one of two neighbors on a side, the one next to the passage is kept."""
    nodes, by_id = grouped([
        ("b3", 3, 600, "p5", 0.9), ("b4", 4, 600, "p5", 0.9), ("p5", 5, 600, None, 0.9),
    ])
    assert kept_ids(nodes, by_id, 1300) == ["b4", "p5"]


def test_the_best_passage_is_kept_even_when_its_neighbors_do_not_fit() -> None:
    """A long best passage is sent alone; its neighbors are dropped, never the passage."""
    nodes, by_id = grouped([("b4", 4, 300, "p5", 0.9), ("p5", 5, 1500, None, 0.9)])
    assert kept_ids(nodes, by_id, 1000) == ["p5"]
