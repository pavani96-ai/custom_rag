"""Question split: a multihop question's parts are searched and reranked on their own."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from llama_index.core.schema import NodeWithScore, TextNode
from route_patches import patch_routes

from app.api import question_router
from app.config.settings import Settings
from app.rag.prompts.prompts import QUESTION_SPLIT_PROMPT
from app.rag.retrieval import retrieval
from app.rag.services import hybrid_pipeline
from app.schema.models import CitedPassage, Passage, SearchIn


def passage(text: str, score: float = 1.0) -> Passage:
    """Build a passage with its own chunk ID."""
    return Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="novel.txt", page=1, text=text,
        score=score,
    )


def node(node_id: str, score: float) -> NodeWithScore:
    """Build a scored node."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


def settings(**values: Any) -> Settings:
    """Settings with a Jina key, neighbors off, and any overrides."""
    return Settings(jina_api_key="test", neighbor_chunks=0, neighbor_chunks_multihop=0, **values)


def test_clean_parts_drops_repeats_and_the_question_and_caps_the_count() -> None:
    reply = json.dumps({"parts": [" Who  came? ", "Who came?", "Q", "Why?", "Where?", "When?"]})
    assert hybrid_pipeline.clean_parts(reply, "q", 3) == ["Who came?", "Why?", "Where?"]


def test_clean_parts_returns_nothing_for_an_unusable_reply() -> None:
    assert hybrid_pipeline.clean_parts("not json", "q", 4) == []


def test_split_question_asks_the_small_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = Mock()
    llm.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content=json.dumps({"parts": ["How old was Antony?"]}))
    )
    built: list[str] = []
    monkeypatch.setattr(
        hybrid_pipeline, "build_llm", lambda s, model, level: built.append(model) or llm
    )
    config = settings(gemini_summary_model="small-model")
    assert hybrid_pipeline.split_question(config, "How old was Antony, and why?") == [
        "How old was Antony?"
    ]
    assert built == ["small-model"]
    assert llm.chat.call_count == 1
    prompt = llm.chat.call_args.args[0][0].content
    assert json.dumps("How old was Antony, and why?") in prompt


def test_split_prompt_asks_for_short_plain_parts_with_an_example() -> None:
    """2026-12-08: long abstract parts found nothing; short plain parts reached N014's passage."""
    prompt = QUESTION_SPLIT_PROMPT.format(max_parts=4, question=json.dumps("Who came, and why?"))
    assert "at most 4" in prompt
    assert "at most 12 words" in prompt
    assert "Parts: [" in prompt
    assert prompt.endswith('Question: "Who came, and why?"')


def test_split_failure_searches_the_question_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: Any) -> None:
        raise RuntimeError("504")

    monkeypatch.setattr(hybrid_pipeline, "build_llm", failing)
    assert hybrid_pipeline.split_question(settings(), "question") == []


@pytest.mark.parametrize(
    ("enabled", "multihop", "spread", "expected"),
    [(True, True, False, True), (True, False, False, False), (True, True, True, False),
     (False, True, False, False)],
)
def test_only_multihop_questions_that_are_not_spread_are_split(
    enabled: bool, multihop: bool, spread: bool, expected: bool
) -> None:
    body = SearchIn(query="q", multihop=multihop, spread=spread)
    config = settings(question_split_enabled=enabled)
    assert hybrid_pipeline.wants_split(config, body) is expected


def test_take_in_turn_alternates_rankings_without_repeats() -> None:
    whole = [node("a", 0.9), node("b", 0.8), node("c", 0.7)]
    part = [node("x", 0.9), node("a", 0.5), node("y", 0.4)]
    merged = retrieval.take_in_turn([whole, part], 4)
    assert [m.node.node_id for m in merged] == ["a", "x", "b", "c"]


def test_each_part_is_reranked_against_its_own_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """N013: the part's passage ranked low against the whole question but first for the part."""
    whole = [passage("about a hat"), passage("about a door")]
    bangs = passage("bangs and explosions")
    queries: list[str] = []

    def rerank(nodes: list[NodeWithScore], query: str, top_n: int, s: Settings) -> list:
        queries.append(query)
        return [NodeWithScore(node=n.node, score=0.9 - i / 10) for i, n in enumerate(nodes)]

    monkeypatch.setattr(retrieval, "_run_rerank", rerank)
    searches = [("whole question", whole), ("What did Mrs. Stevens hear?", [bangs])]
    sources = retrieval.rerank_part_searches(searches, 3, settings())
    assert queries == ["whole question", "What did Mrs. Stevens hear?"]
    assert [s.passage.text for s in sources] == ["about a hat", "bangs and explosions",
                                                 "about a door"]


def test_passages_under_the_minimum_score_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    def rerank(nodes: list[NodeWithScore], query: str, top_n: int, s: Settings) -> list:
        return [NodeWithScore(node=nodes[0].node, score=0.9 if query == "whole" else 0.1)]

    monkeypatch.setattr(retrieval, "_run_rerank", rerank)
    searches = [("whole", [passage("good")]), ("part", [passage("weak")])]
    sources = retrieval.rerank_part_searches(searches, 5, settings(rerank_min_score=0.5))
    assert [s.passage.text for s in sources] == ["good"]


class Recorder:
    """Records search calls and stands in for search and both rerank paths."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.searches: list[tuple[str, int]] = []
        self.part_searches: list[list[str]] = []
        self.single: list[str] = []

    def search(self, db: Any, cid: Any, body: SearchIn, embedder: Any, s: Settings) -> list:
        """Record the query and candidate count."""
        self.searches.append((body.query, body.top_k))
        return [passage(body.query)]

    def rerank_parts(self, searches: list, s: Settings, multihop: bool = False) -> list:
        """Record the questions of a split rerank."""
        self.part_searches.append([query for query, _ in searches])
        return [CitedPassage(source_id=1, passage=searches[0][1][0], rerank_score=1.0)]

    def rerank(self, passages: list, query: str, top_n: int, s: Settings, m: bool) -> list:
        """Record a single rerank."""
        self.single.append(query)
        return [CitedPassage(source_id=1, passage=passages[0], rerank_score=1.0)]


def patched(monkeypatch: pytest.MonkeyPatch, parts: list[str]) -> tuple[Recorder, list[str]]:
    """Patch search, rerank, and the split; return the recorder and the split's questions."""
    recorder = Recorder()
    asked: list[str] = []
    patch_routes(monkeypatch, "search_passages", recorder.search)
    patch_routes(monkeypatch, "rerank_part_sources", recorder.rerank_parts)
    patch_routes(monkeypatch, "rerank_sources", recorder.rerank)
    patch_routes(monkeypatch, "split_question", lambda s, question: asked.append(question) or parts
    )
    return recorder, asked


def test_multihop_question_searches_the_whole_and_each_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, asked = patched(monkeypatch, ["part one?", "part two?"])
    config = settings()
    body = SearchIn(query="whole?", multihop=True)
    hybrid_pipeline.retrieve_sources(Mock(), uuid4(), body, Mock(), config)
    assert asked == ["whole?"]
    assert recorder.searches == [
        ("whole?", config.rerank_candidates), ("part one?", config.question_part_candidates),
        ("part two?", config.question_part_candidates),
    ]
    assert recorder.part_searches == [["whole?", "part one?", "part two?"]]
    assert recorder.single == []


def test_single_part_question_makes_no_split_call(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder, asked = patched(monkeypatch, ["unused?"])
    hybrid_pipeline.retrieve_sources(Mock(), uuid4(), SearchIn(query="q?"), Mock(), settings())
    assert asked == []
    assert recorder.searches == [("q?", 40)]
    assert recorder.single == ["q?"]


def test_no_parts_falls_back_to_one_search(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder, asked = patched(monkeypatch, [])
    body = SearchIn(query="q?", multihop=True)
    hybrid_pipeline.retrieve_sources(Mock(), uuid4(), body, Mock(), settings())
    assert asked == ["q?"]
    assert recorder.single == ["q?"]
    assert recorder.part_searches == []


def test_plan_steps_are_not_split_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The planner already wrote each document step as one sub-question."""
    recorder, asked = patched(monkeypatch, ["unused?"])
    patch_routes(monkeypatch, "generate_answer", Mock())
    patch_routes(monkeypatch, "answer_from_generated", Mock())
    body = SearchIn(query="step?", multihop=True)
    question_router.answer_documents(
        Mock(), Mock(), uuid4(), body, True, settings(), split=False
    )
    assert asked == []
    assert recorder.single == ["step?"]
