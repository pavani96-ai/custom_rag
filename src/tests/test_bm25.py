"""BM25 keyword branch and reciprocal rank fusion. No test calls OpenSearch or a model."""

from unittest.mock import Mock

from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import get_settings
from app.rag.ingestion.keyword import bm25_body, bm25_search, hit_to_node
from app.rag.retrieval.retrieval import weighted_fusion


def scored(node_id: str, score: float = 1.0) -> NodeWithScore:
    """Return a scored node with the given ID."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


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
                    "_id": "node-1", "_score": 7.5,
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


def test_weighted_fusion_merges_ranks_not_raw_scores() -> None:
    """Branches on very different score scales combine by rank: weight / (rrf_k + rank)."""
    big = [
        NodeWithScore(node=TextNode(id_="a", text="a"), score=900.0),
        NodeWithScore(node=TextNode(id_="b", text="b"), score=100.0),
    ]
    small = [
        NodeWithScore(node=TextNode(id_="b", text="b"), score=0.9),
        NodeWithScore(node=TextNode(id_="a", text="a"), score=0.1),
    ]

    fused = weighted_fusion([big, small], [0.5, 0.5], top_k=2, rrf_k=60)

    scores = {n.node.node_id: round(n.get_score(), 9) for n in fused}
    expected = round(0.5 / 61 + 0.5 / 62, 9)
    assert scores == {"a": expected, "b": expected}


def test_graph_only_top_hit_survives_a_crowded_keyword_branch() -> None:
    """A node only the graph ranks first still makes the cut when keyword scores cluster high.

    With min-max score fusion every keyword hit here scored about 0.7, above the graph node's
    0.5, so 40 keyword hits pushed it out (H01, 2026-12-07 eval). By rank it beats keyword
    ranks past 25.
    """
    keyword = [scored(f"k{rank}", 10.0 - rank * 0.01) for rank in range(40)] + [scored("low", 0)]
    graph = [scored("graph_find", 3.0)]

    fused = weighted_fusion([keyword, graph], [0.7, 0.5], top_k=40, rrf_k=60)

    assert "graph_find" in [match.node.node_id for match in fused]


def test_single_hit_branch_gets_its_rank_one_share() -> None:
    """A branch with one hit gives it weight / (rrf_k + 1)."""
    fused = weighted_fusion([[scored("only")]], [0.6], top_k=1, rrf_k=60)

    assert fused[0].get_score() == 0.6 / 61
