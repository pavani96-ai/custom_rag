"""Tests for the passage budget applied after reranking: minimum score and total characters."""

from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.retrieval.retrieval import _within_budget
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
