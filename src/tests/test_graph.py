"""Tests for the knowledge graph branch. No Neo4j or model call is made."""

from typing import Any

import pytest
from async_fakes import aresult
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.retrieval import retrieval
from tests.chunk_fakes import FakeChunkStore

pytestmark = pytest.mark.anyio


def node(node_id: str, score: float) -> NodeWithScore:
    """Return a scored node with the given ID."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


async def fuse(settings: Settings, multihop: bool = False) -> list[NodeWithScore]:
    """Run fused_search with fake clients (the branches are patched by each test)."""
    return await retrieval.fused_search(
        None, None, "c", ["d"], 5, "q", settings,  # type: ignore[arg-type]
        multihop=multihop, query_embedding=[0.0],
    )


def patch_branches(monkeypatch: pytest.MonkeyPatch, graph: Any) -> None:
    """Fix the vector and keyword results and replace the graph search."""
    monkeypatch.setattr(retrieval, "_vector_branch", aresult(lambda *args: [node("v", 1.0)]))
    monkeypatch.setattr(retrieval, "_keyword_branch", aresult(lambda *args: [node("k", 1.0)]))
    monkeypatch.setattr(retrieval, "graph_search", graph)


async def test_graph_failure_keeps_vector_and_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph error is logged and dropped; the other two branches still answer."""

    async def broken(*args: Any) -> list[NodeWithScore]:
        raise ConnectionError("neo4j down")

    patch_branches(monkeypatch, broken)
    matches = await fuse(Settings(RETRIEVAL_GRAPH_WEIGHT=0.5))
    assert {match.node.node_id for match in matches} == {"v", "k"}


class FakeStore:
    """Answers the two graph queries and records the scope each one was given."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def structured_query(self, query: str, param_map: dict[str, Any]) -> list[dict[str, Any]]:
        """Return direct hits for the first query and a second-hop hit for the other."""
        self.calls.append(param_map)
        if "seeds" in param_map:
            return [{"id": "c1", "score": 2.0}, {"id": "c2", "score": 1.0}]
        return [{"id": "c3", "score": 0.5}]


class FakeClient:
    """Records the OpenSearch body and returns two chunks, one more than scored order needs."""

    def __init__(self) -> None:
        self.body: dict[str, Any] = {}

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return hits out of score order."""
        self.body = body
        hit = lambda chunk_id: {  # noqa: E731
            "_id": chunk_id,
            "_score": 1.0,
            "_source": {"text": chunk_id, "metadata": {}},
        }
        return {"hits": {"hits": [hit("c2"), hit("c1")]}}


def test_unchanged_document_is_not_rebuilt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stored graph with the same identity returns early: no model call, no writes."""
    from app.rag.ingestion import graph_build as build
    from app.rag.storage import graph_store

    chunks = [("c1", "a")]
    settings = Settings()
    identity = build.graph_identity(chunks, build.graph_model(settings), 10)
    monkeypatch.setattr(graph_store, "get_graph_store", lambda s: object())
    monkeypatch.setattr(graph_store, "stored_identity", lambda store, document_id: identity)
    monkeypatch.setattr(
        graph_store, "delete_document_graph", lambda *a: pytest.fail("graph was rebuilt")
    )
    store = FakeChunkStore(existing=chunks)
    assert build.build_document_graph(store, settings, "d", "c") == "unchanged"  # type: ignore[arg-type]


def test_rebuilding_a_graph_keeps_the_chunk_nodes() -> None:
    """Deleting a document's graph removes links and orphan entities, never its chunks."""
    from app.rag.storage.graph_store import delete_document_graph

    class Store:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def structured_query(self, query: str, param_map: dict[str, Any] | None = None) -> list:
            self.queries.append(query)
            return []

    store = Store()
    delete_document_graph(store, "d1")  # type: ignore[arg-type]
    assert len(store.queries) == 3
    for query in store.queries:
        assert "DETACH DELETE c" not in query and "DETACH DELETE n" not in query
    assert "DELETE m" in store.queries[1]


def test_entities_with_empty_names_are_dropped() -> None:
    """A name that is blank after normalizing never reaches the embedder or the graph."""
    from llama_index.core.graph_stores.types import (
        KG_NODES_KEY,
        KG_RELATIONS_KEY,
        EntityNode,
        Relation,
    )

    from app.rag.ingestion.graph_build import NormalizeEntities

    chunk = TextNode(text="x")
    chunk.metadata[KG_NODES_KEY] = [EntityNode(name="  Sherlock  Holmes "), EntityNode(name=" \n ")]
    chunk.metadata[KG_RELATIONS_KEY] = [
        Relation(label="knows", source_id="Sherlock Holmes", target_id="Watson"),
        Relation(label="knows", source_id="Sherlock Holmes", target_id="  "),
    ]
    NormalizeEntities()([chunk])
    assert [entity.name for entity in chunk.metadata[KG_NODES_KEY]] == ["sherlock holmes"]
    assert [relation.target_id for relation in chunk.metadata[KG_RELATIONS_KEY]] == ["watson"]
