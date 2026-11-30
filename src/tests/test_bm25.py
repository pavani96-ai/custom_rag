"""BM25 keyword branch and reciprocal rank fusion. No test calls OpenSearch or a model."""

from unittest.mock import Mock

from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import get_settings
from app.rag.ingestion.keyword import bm25_body, bm25_search, hit_to_node
from app.rag.retrieval.retrieval import RRF_K, reciprocal_rank_fusion, weighted_fusion


def scored(node_id: str) -> NodeWithScore:
    """Return a scored node with the given ID."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=1.0)


def test_bm25_body_scopes_to_collection_and_documents() -> None:
    """The match query on the text field is filtered by term and terms, never string-built."""
    body = bm25_body("budget 2026", "collection-1", ["doc-a", "doc-b"], 5, "text")

    assert body["size"] == 5
    bool_query = body["query"]["bool"]
    assert bool_query["must"] == {"match": {"text": {"query": "budget 2026"}}}
    assert {"term": {"metadata.collection_id.keyword": "collection-1"}} in bool_query["filter"]
    assert {"terms": {"metadata.source_document_id.keyword": ["doc-a", "doc-b"]}} in bool_query[
        "filter"
    ]


def test_bm25_search_reads_hits_through_the_native_client() -> None:
    """The search goes to the chunk index and each hit keeps its ID, text, and metadata."""
    client = Mock()
    client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "node-1",
                    "_score": 7.5,
                    "_source": {"text": "Budget is 40k.", "metadata": {"chunk_id": "c1"}},
                }
            ]
        }
    }
    settings = get_settings()

    nodes = bm25_search(client, "budget", "collection-1", ["doc-a"], 3, settings)

    assert client.search.call_args.kwargs["index"] == settings.opensearch_index_name
    assert nodes[0].node.node_id == "node-1"
    assert nodes[0].node.get_content() == "Budget is 40k."
    assert nodes[0].node.metadata["chunk_id"] == "c1"
    assert nodes[0].get_score() == 7.5


def test_hit_without_score_gets_zero() -> None:
    """A hit with no score is kept with score zero rather than failing the search."""
    node = hit_to_node({"_id": "n", "_source": {"text": "t"}}, "text")

    assert node.get_score() == 0.0


def test_rrf_ranks_nodes_found_by_both_branches_first() -> None:
    """A node ranked in both branches beats nodes found by only one branch."""
    vector = [scored("a"), scored("b"), scored("c")]
    keyword = [scored("b"), scored("d"), scored("a")]

    fused = reciprocal_rank_fusion([vector, keyword], top_k=10)

    # b: rank 2 in vector and rank 1 in keyword. a: rank 1 in vector and rank 3 in keyword.
    assert [n.node.node_id for n in fused] == ["b", "a", "d", "c"]
    scores = {n.node.node_id: n.get_score() for n in fused}
    assert scores["a"] == 1 / (RRF_K + 1) + 1 / (RRF_K + 3)
    assert scores["b"] == 1 / (RRF_K + 2) + 1 / (RRF_K + 1)


def test_rrf_keeps_only_top_k_and_one_copy_per_node() -> None:
    """Duplicates across branches appear once, and the result is cut to top_k."""
    vector = [scored("a"), scored("b")]
    keyword = [scored("a"), scored("c")]

    fused = reciprocal_rank_fusion([vector, keyword], top_k=2)

    ids = [n.node.node_id for n in fused]
    assert len(ids) == 2 and len(set(ids)) == 2
    assert ids[0] == "a"


def test_weighted_fusion_uses_the_weights() -> None:
    """A heavier vector weight puts the vector branch's top node first."""
    vector = [
        NodeWithScore(node=TextNode(id_="v", text="v"), score=0.9),
        NodeWithScore(node=TextNode(id_="k", text="k"), score=0.1),
    ]
    keyword = [
        NodeWithScore(node=TextNode(id_="k", text="k"), score=0.9),
        NodeWithScore(node=TextNode(id_="v", text="v"), score=0.1),
    ]

    favor_vector = weighted_fusion([vector, keyword], [0.9, 0.1], top_k=2)
    favor_keyword = weighted_fusion([vector, keyword], [0.1, 0.9], top_k=2)

    assert favor_vector[0].node.node_id == "v"
    assert favor_keyword[0].node.node_id == "k"


def test_weighted_fusion_rescales_each_branch() -> None:
    """Scores on very different scales still combine by their 0..1 rescaled values."""
    big = [
        NodeWithScore(node=TextNode(id_="a", text="a"), score=900.0),
        NodeWithScore(node=TextNode(id_="b", text="b"), score=100.0),
    ]
    small = [
        NodeWithScore(node=TextNode(id_="b", text="b"), score=0.9),
        NodeWithScore(node=TextNode(id_="a", text="a"), score=0.1),
    ]

    fused = weighted_fusion([big, small], [0.5, 0.5], top_k=2)

    scores = {n.node.node_id: round(n.get_score(), 6) for n in fused}
    assert scores == {"a": 0.5, "b": 0.5}


def test_single_hit_branch_counts_as_full_score() -> None:
    """A branch with one hit gives that hit its full weight."""
    fused = weighted_fusion([[scored("only")]], [0.6], top_k=1)

    assert fused[0].get_score() == 0.6
