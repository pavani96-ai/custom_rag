"""Tests for the knowledge graph branch. No Neo4j, OpenSearch, or model call is made."""

from typing import Any

import pytest
from llama_index.core.graph_stores.types import KG_NODES_KEY, KG_RELATIONS_KEY, EntityNode, Relation
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import Settings
from app.rag.graph import search as graph_search_module
from app.rag.graph.build import MentionRecorder, chunk_nodes, graph_model
from app.rag.graph.search import load_chunk_nodes, ranked_chunk_ids
from app.rag.retrieval import retrieval


def node(node_id: str, score: float) -> NodeWithScore:
    """Return a scored node with the given ID."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


def fuse(settings: Settings, multihop: bool = False) -> list[NodeWithScore]:
    """Run fused_search with fake clients (the branches are patched by each test)."""
    return retrieval.fused_search(
        index=None,  # type: ignore[arg-type]
        client=None,  # type: ignore[arg-type]
        collection_id="c",
        document_ids=["d"],
        top_k=5,
        query="q",
        settings=settings,
        multihop=multihop,
    )


def patch_branches(monkeypatch: pytest.MonkeyPatch, graph: Any) -> None:
    """Fix the vector and keyword results and replace the graph search."""
    monkeypatch.setattr(retrieval, "_vector_branch", lambda *args: [node("v", 1.0)])
    monkeypatch.setattr(retrieval, "_keyword_branch", lambda *args: [node("k", 1.0)])
    monkeypatch.setattr(retrieval, "graph_search", graph)


def test_graph_branch_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """With weight 0 the graph is never called, so it costs nothing."""

    def must_not_run(*args: Any) -> list[NodeWithScore]:
        raise AssertionError("graph search ran while its weight is 0")

    patch_branches(monkeypatch, must_not_run)
    matches = fuse(Settings(RETRIEVAL_GRAPH_WEIGHT=0))
    assert {match.node.node_id for match in matches} == {"v", "k"}


def test_graph_branch_adds_candidates_when_weighted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A positive weight adds the graph's chunks to the fused list."""
    patch_branches(monkeypatch, lambda *args: [node("g", 2.0)])
    matches = fuse(Settings(RETRIEVAL_GRAPH_WEIGHT=0.5))
    assert {match.node.node_id for match in matches} == {"v", "k", "g"}


def test_graph_failure_keeps_vector_and_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph error is logged and dropped; the other two branches still answer."""

    def broken(*args: Any) -> list[NodeWithScore]:
        raise ConnectionError("neo4j down")

    patch_branches(monkeypatch, broken)
    matches = fuse(Settings(RETRIEVAL_GRAPH_WEIGHT=0.5))
    assert {match.node.node_id for match in matches} == {"v", "k"}


def test_multihop_uses_its_own_weight_and_more_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multihop turns the graph on by its own weight and asks for graph_multihop_top_k chunks."""
    seen: dict[str, Any] = {}

    def graph(client, query, collection_id, document_ids, top_k, multihop, settings):
        seen.update(top_k=top_k, multihop=multihop)
        return [node("g", 1.0)]

    patch_branches(monkeypatch, graph)
    settings = Settings(
        RETRIEVAL_GRAPH_WEIGHT=0, RETRIEVAL_GRAPH_MULTIHOP_WEIGHT=0.5, GRAPH_MULTIHOP_TOP_K=33
    )
    assert "g" not in {match.node.node_id for match in fuse(settings)}
    assert not seen
    assert "g" in {match.node.node_id for match in fuse(settings, multihop=True)}
    assert seen == {"top_k": 33, "multihop": True}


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


def test_second_hop_runs_only_for_multihop_and_stays_below_direct_hits() -> None:
    """One query for a plain question; a second, scoped one adds chunks ranked after direct hits."""
    plain = FakeStore()
    assert [i for i, _ in ranked_chunk_ids(plain, ["e"], "col", ["d"], 10, False)] == ["c1", "c2"]
    assert len(plain.calls) == 1
    multi = FakeStore()
    ranked = ranked_chunk_ids(multi, ["e"], "col", ["d"], 10, True)
    assert [chunk_id for chunk_id, _ in ranked] == ["c1", "c2", "c3"]
    assert all(call["collection_id"] == "col" and call["document_ids"] == ["d"]
               for call in multi.calls)


class FakeClient:
    """Records the OpenSearch body and returns two chunks, one more than scored order needs."""

    def __init__(self) -> None:
        self.body: dict[str, Any] = {}

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return hits out of score order."""
        self.body = body
        hit = lambda chunk_id: {  # noqa: E731
            "_id": chunk_id, "_score": 1.0, "_source": {"text": chunk_id, "metadata": {}}
        }
        return {"hits": {"hits": [hit("c2"), hit("c1")]}}


def test_chunks_load_with_the_collection_filter_in_score_order() -> None:
    """The OpenSearch query is scoped to the collection and documents; results keep graph order."""
    client = FakeClient()
    nodes = load_chunk_nodes(client, [("c1", 3.0), ("c2", 1.0)], "col", ["d"], Settings())  # type: ignore[arg-type]
    assert [match.node.node_id for match in nodes] == ["c1", "c2"]
    filters = client.body["query"]["bool"]["filter"]
    assert {"term": {"metadata.collection_id.keyword": "col"}} in filters
    assert {"terms": {"metadata.source_document_id.keyword": ["d"]}} in filters


def test_no_scored_chunks_makes_no_search() -> None:
    """Nothing to load means no OpenSearch call."""
    assert load_chunk_nodes(None, [], "col", ["d"], Settings()) == []  # type: ignore[arg-type]


def test_mention_recorder_records_every_chunk_entity_pair() -> None:
    """Each chunk is linked to every entity it names, including ones LlamaIndex would skip."""
    recorder = MentionRecorder()
    first, second = TextNode(id_="c1", text="a"), TextNode(id_="c2", text="b")
    for chunk in (first, second):
        chunk.metadata[KG_NODES_KEY] = [EntityNode(name="Holmes")]
        chunk.metadata[KG_RELATIONS_KEY] = [
            Relation(label="KNOWS", source_id="Holmes", target_id="Watson")
        ]
    recorder([first, second])
    assert recorder.pairs == [
        ("c1", "Holmes"), ("c1", "Watson"), ("c2", "Holmes"), ("c2", "Watson")
    ]


def test_chunk_nodes_carry_scope_fields_and_keep_them_out_of_text() -> None:
    """Graph chunk nodes keep collection and document IDs out of embedded and model text."""
    nodes = chunk_nodes([("c1", "text")], "doc", "col")
    assert nodes[0].node_id == "c1"
    assert nodes[0].metadata == {"collection_id": "col", "source_document_id": "doc"}
    assert nodes[0].get_content() == "text"


def test_extraction_model_defaults_to_the_small_summary_model() -> None:
    """GRAPH_EXTRACT_MODEL empty means the small model, never the answer model."""
    settings = Settings(GRAPH_EXTRACT_MODEL="")
    assert graph_model(settings) == settings.gemini_summary_model
    assert graph_model(Settings(GRAPH_EXTRACT_MODEL="x")) == "x"


def test_search_returns_nothing_when_no_entity_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """No seed entity means no chunk query and no OpenSearch call."""
    monkeypatch.setattr(graph_search_module, "get_graph_store", lambda settings: object())
    monkeypatch.setattr(graph_search_module, "seed_entities", lambda *args: [])
    result = graph_search_module.graph_search(None, "q", "col", ["d"], 5, False, Settings())  # type: ignore[arg-type]
    assert result == []


def test_entity_names_are_normalized_so_variants_share_a_node() -> None:
    """Case and spacing variants of one name become one entity ID (names are IDs in Neo4j)."""
    from app.rag.graph.build import NormalizeEntities, normalize_name

    assert normalize_name("  Sherlock   Holmes ") == "sherlock holmes"
    chunk = TextNode(id_="c1", text="a")
    chunk.metadata[KG_NODES_KEY] = [EntityNode(name="Sherlock  Holmes")]
    chunk.metadata[KG_RELATIONS_KEY] = [
        Relation(label="KNOWS", source_id="Sherlock  Holmes", target_id="DR. Watson")
    ]
    NormalizeEntities()([chunk])
    assert chunk.metadata[KG_NODES_KEY][0].id == "sherlock holmes"
    relation = chunk.metadata[KG_RELATIONS_KEY][0]
    assert (relation.source_id, relation.target_id) == ("sherlock holmes", "dr. watson")


def test_graph_identity_changes_with_text_model_or_settings() -> None:
    """The same chunks, model and settings hash the same; any change gives a new hash."""
    from app.rag.graph.build import graph_identity

    chunks = [("c1", "a"), ("c2", "b")]
    base = graph_identity(chunks, "m", 10)
    assert base == graph_identity(list(chunks), "m", 10)
    assert base != graph_identity([("c1", "a"), ("c2", "B")], "m", 10)
    assert base != graph_identity(chunks, "other", 10)
    assert base != graph_identity(chunks, "m", 5)


def test_unchanged_document_is_not_rebuilt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stored graph with the same identity returns early: no model call, no writes."""
    from app.rag.graph import build

    chunks = [("c1", "a")]
    settings = Settings()
    identity = build.graph_identity(chunks, build.graph_model(settings), 10)
    monkeypatch.setattr(build, "load_all_chunks", lambda *args: chunks)
    monkeypatch.setattr(build, "get_graph_store", lambda s: object())
    monkeypatch.setattr(build, "stored_identity", lambda store, document_id: identity)
    built: list[str] = []
    monkeypatch.setattr(build, "build_communities", lambda *args: built.append(args[1]) or 0)
    monkeypatch.setattr(
        build, "delete_document_graph", lambda *a: pytest.fail("graph was rebuilt")
    )
    assert build.build_document_graph(None, settings, "d", "c") == "unchanged"  # type: ignore[arg-type]
    assert built == ["d"]  # missing community summaries are still filled in


def test_only_entity_names_are_embedded_and_written() -> None:
    """Entity names are embedded once each, in batches; no chunk text goes to the embedder."""
    from app.rag.graph.build import embed_entities

    class Embedder:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(texts)
            return [[1.0] for _ in texts]

    class Store:
        def __init__(self) -> None:
            self.rows: list[dict[str, Any]] = []

        def structured_query(self, query: str, param_map: dict[str, Any]) -> list[Any]:
            self.rows += param_map["rows"]
            return []

    embedder, store = Embedder(), Store()
    embed_entities(store, embedder, ["b", "a", "b", "c"], 2)  # type: ignore[arg-type]
    assert embedder.calls == [["a", "b"], ["c"]]
    assert [row["id"] for row in store.rows] == ["a", "b", "c"]
