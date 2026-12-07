"""Tests for collection communities and the broad route. No Neo4j, OpenSearch or model call."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import Settings
from app.rag.graph import broad_search, collection_communities
from app.rag.graph.collection_communities import (
    community_sources,
    leiden_communities,
    relation_lines,
)


class FakeLLM:
    """Counts calls and returns a reply chosen by the prompt."""

    def __init__(self, reply: Any = "answer") -> None:
        self.prompts: list[str] = []
        self.reply = reply

    def complete(self, prompt: str) -> SimpleNamespace:
        """Record the prompt and return the reply."""
        self.prompts.append(prompt)
        return SimpleNamespace(text=self.reply(prompt) if callable(self.reply) else self.reply)


class FakeStore:
    """Answers the identity and community queries and records every call."""

    def __init__(self, stored: str | None = None, rows: list[dict] | None = None) -> None:
        self.stored = stored
        self.rows = rows or []
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def structured_query(
        self, query: str, param_map: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Return the stored identity, the community rows, or nothing."""
        self.queries.append((query, param_map or {}))
        if "s.identity AS identity" in query:
            return [{"identity": self.stored}] if self.stored else []
        if "GraphDocument" in query:
            return [{"document_id": "d1", "identity": "g1"}]
        if "c.text AS text" in query:
            return self.rows
        return []


def settings() -> Settings:
    """Settings with small limits for the tests."""
    return Settings(_env_file=None, graph_broad_entities=4, graph_broad_communities=2)


def two_clusters() -> list[tuple[str, str, str]]:
    """Two triangles of entities joined by no edge, and one pair."""
    return [
        ("a", "KNOWS", "b"), ("b", "KNOWS", "c"), ("a", "KNOWS", "c"), ("x", "KNOWS", "y"),
        ("y", "KNOWS", "z"), ("x", "KNOWS", "z"), ("p", "KNOWS", "q"),
    ]


def test_leiden_groups_clusters_and_drops_small_ones() -> None:
    """Two triangles become two communities; the pair is below the minimum size."""
    assert sorted(leiden_communities(two_clusters(), 3, 10)) == [["a", "b", "c"], ["x", "y", "z"]]
    assert leiden_communities([], 3, 10) == []


def test_community_sources_rank_chunks_and_name_their_documents() -> None:
    """The chunk naming most members comes first; documents are those of the chosen chunks."""
    mentions = [("c1", "d1", "a"), ("c2", "d2", "a"), ("c2", "d2", "b"), ("c3", "d3", "x")]
    chunks, documents = community_sources(["a", "b"], mentions, max_chunks=2)
    assert chunks == ["c2", "c1"]
    assert documents == ["d1", "d2"]


def test_relation_lines_keep_only_edges_inside_the_community() -> None:
    """An edge to an entity outside the community is left out."""
    lines = relation_lines(["a", "b"], [("a", "KNOWS", "b"), ("a", "KNOWS", "x")])
    assert lines == ["a knows b"]


def test_edges_query_keeps_relations_from_this_collection_only() -> None:
    """A relation is used only when its source chunk belongs to the collection."""
    store = FakeStore()
    collection_communities.collection_edges(store, "col")
    query, params = store.queries[0]
    assert "triplet_source_id" in query and "source.collection_id = $collection_id" in query
    assert params == {"collection_id": "col"}


def test_unchanged_graphs_make_no_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same document graphs and settings: the stored reports are kept, no model is built."""
    config = settings()
    identity = collection_communities.collection_identity(FakeStore(), "col", config)
    monkeypatch.setattr(
        collection_communities, "get_graph_store", lambda s: FakeStore(stored=identity)
    )
    monkeypatch.setattr(
        collection_communities, "build_llm", lambda *a, **k: pytest.fail("model built")
    )
    assert collection_communities.build_collection_communities(None, config, "col") == "unchanged"


def test_one_report_per_community_with_members_and_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each community costs one model call; stored rows carry members and source documents."""
    store, llm = FakeStore(), FakeLLM("report")
    passage = SimpleNamespace(node=SimpleNamespace(get_content=lambda: "text"))
    monkeypatch.setattr(collection_communities, "get_graph_store", lambda s: store)
    monkeypatch.setattr(collection_communities, "build_llm", lambda *a, **k: llm)
    monkeypatch.setattr(collection_communities, "collection_edges", lambda *a: two_clusters())
    monkeypatch.setattr(
        collection_communities, "collection_mentions",
        lambda *a: [("c1", "d1", "a"), ("c2", "d2", "x")],
    )
    monkeypatch.setattr(collection_communities, "load_chunk_nodes", lambda *a: [passage])
    assert collection_communities.build_collection_communities(None, settings(), "col") == "built"
    assert len(llm.prompts) == 2
    rows = next(p["rows"] for q, p in store.queries if "UNWIND $rows" in q)
    assert sorted((r["members"], r["document_ids"]) for r in rows) == [
        (["a", "b", "c"], ["d1"]),
        (["x", "y", "z"], ["d2"]),
    ]


def test_reports_are_scoped_to_ready_documents_and_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The community query is scoped to the collection, its ready documents and the seeds."""
    store = FakeStore(rows=[{"text": "r1"}, {"text": "r2"}])
    monkeypatch.setattr(broad_search, "get_graph_store", lambda s: store)
    seen: dict[str, Any] = {}

    def seeds(store: Any, question: str, config: Settings, limit: int) -> list[str]:
        """Record the seed limit and return two entities."""
        seen["limit"] = limit
        return ["a", "x"]

    monkeypatch.setattr(broad_search, "seed_entities", seeds)
    reports = broad_search.relevant_reports(settings(), "Themes?", "col", ["d1", "d2"])
    assert reports == ["r1", "r2"]
    params = store.queries[0][1]
    assert params["collection_id"] == "col" and params["document_ids"] == ["d1", "d2"]
    assert params["seeds"] == ["a", "x"] and params["limit"] == 2
    assert seen["limit"] == 4 * broad_search.SEED_OVERFETCH


def test_no_seeds_means_no_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    """No entity matches the question: no community is read."""
    store = FakeStore(rows=[{"text": "r1"}])
    monkeypatch.setattr(broad_search, "get_graph_store", lambda s: store)
    monkeypatch.setattr(broad_search, "seed_entities", lambda *a: [])
    assert broad_search.relevant_reports(settings(), "Q?", "col", ["d1"]) == []
    assert store.queries == []


def test_map_per_report_then_one_combining_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """One map call per report; NONE replies are dropped before the single reduce call."""
    small = FakeLLM(lambda prompt: "NONE" if "r2" in prompt else "- fact")
    large = FakeLLM("final")
    monkeypatch.setattr(broad_search, "build_llm", lambda *a, **k: small)
    monkeypatch.setattr(broad_search, "_summary_llm", lambda s: large)
    assert broad_search.answer_broad(settings(), "Themes?", ["r1", "r2"]) == "final"
    assert len(small.prompts) == 2 and len(large.prompts) == 1
    assert "Answer 1:\n- fact" in large.prompts[0] and "Answer 2" not in large.prompts[0]


def test_no_useful_report_gives_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every report says NONE: no combining call, and the caller uses document search."""
    large = FakeLLM("final")
    monkeypatch.setattr(broad_search, "build_llm", lambda *a, **k: FakeLLM("NONE"))
    monkeypatch.setattr(broad_search, "_summary_llm", lambda s: large)
    assert broad_search.answer_broad(settings(), "Q?", ["r1"]) is None
    assert large.prompts == []
