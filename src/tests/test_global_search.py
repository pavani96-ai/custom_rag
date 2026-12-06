"""Tests for community summaries and global search. No Neo4j or model call is made."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import Settings
from app.rag.graph import communities, global_search
from app.rag.graph.communities import find_communities


class FakeLLM:
    """Counts calls and returns a fixed reply or one chosen by the prompt."""

    def __init__(self, reply: Any = "report") -> None:
        self.prompts: list[str] = []
        self.reply = reply

    def complete(self, prompt: str) -> SimpleNamespace:
        """Record the prompt and return the reply."""
        self.prompts.append(prompt)
        text = self.reply(prompt) if callable(self.reply) else self.reply
        return SimpleNamespace(text=text)


def two_clusters() -> list[tuple[str, str, str]]:
    """Two triangles of entities joined by no edge."""
    return [("a", "KNOWS", "b"), ("b", "KNOWS", "c"), ("a", "KNOWS", "c"),
            ("x", "KNOWS", "y"), ("y", "KNOWS", "z"), ("x", "KNOWS", "z"), ("p", "KNOWS", "q")]


def test_louvain_groups_clusters_and_drops_small_ones() -> None:
    """Two triangles become two communities; the pair p-q is below the minimum size."""
    groups = find_communities(two_clusters(), min_size=3, max_count=10)
    assert sorted(groups) == [["a", "b", "c"], ["x", "y", "z"]]
    assert len(find_communities(two_clusters(), min_size=3, max_count=1)) == 1


class FakeStore:
    """Records writes and answers the passage query."""

    def __init__(self) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def structured_query(self, query: str, param_map: dict[str, Any]) -> list[dict[str, Any]]:
        """Return no existing communities and one passage; record every call."""
        self.queries.append((query, param_map))
        if "count(c) AS n" in query:
            return [{"n": 0}]
        return []


def test_one_summary_call_per_community_and_scoped_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each community costs one model call; the stored nodes carry the document and collection."""
    store, llm = FakeStore(), FakeLLM()
    monkeypatch.setattr(communities, "get_graph_store", lambda settings: store)
    monkeypatch.setattr(communities, "build_llm", lambda *args, **kwargs: llm)
    monkeypatch.setattr(communities, "document_edges", lambda *args: two_clusters())
    monkeypatch.setattr(communities, "document_mentions", lambda *args: [("c1", "a"), ("c2", "x")])
    chunks = [("c1", "first text"), ("c2", "second text")]
    assert communities.build_communities(Settings(), "doc", "col", chunks) == 2
    assert len(llm.prompts) == 2
    write = [params for query, params in store.queries if "CREATE" in query][0]
    assert write["document_id"] == "doc" and write["collection_id"] == "col"
    assert len(write["rows"]) == 2


def test_global_search_maps_every_report_drops_none_and_reduces_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N reports give N map calls; NONE replies are dropped; one reduce call merges the rest."""
    mapper = FakeLLM(lambda prompt: "NONE" if "boring" in prompt else "- a fact")
    reducer = FakeLLM("final answer")
    monkeypatch.setattr(global_search, "build_llm", lambda *args, **kwargs: mapper)
    monkeypatch.setattr(global_search, "_summary_llm", lambda settings: reducer)
    reports = ["interesting one", "boring two", "interesting three"]
    answer = global_search.answer_global(Settings(), "What happens?", reports)
    assert answer == "final answer"
    assert len(mapper.prompts) == 3 and len(reducer.prompts) == 1
    assert reducer.prompts[0].count("- a fact") == 2


def test_reduce_prompt_carries_table_facts() -> None:
    """The exact table facts go to the merging call with the question."""
    prompt = global_search.reduce_prompt("Summarize it.", ["- f"], "Table facts: 5 rows")
    assert "Table facts: 5 rows" in prompt and "- f" in prompt


def test_passages_come_from_the_opensearch_chunks_and_position_follows_document_order() -> None:
    """Passage text is the indexed chunk text; the position is the mean chunk order, 0 to 1."""
    chunks = [("c1", "start"), ("c2", "middle"), ("c3", "end")]
    mentions = [("c3", "a"), ("c3", "b"), ("c1", "z")]
    lines, passages, position = communities.community_facts(
        ["a", "b"], [("a", "KNOWS", "b")], mentions, chunks
    )
    assert lines == ["a knows b"] and passages == ["end"] and position == 1.0
