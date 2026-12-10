"""Tests for the async Vertex reranker: request shape, order, empty text. No network."""

from types import SimpleNamespace
from typing import Any

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.rag.providers import reranker
from app.rag.providers.reranker import AsyncVertexRerank


def _nodes() -> list[NodeWithScore]:
    """Three candidate passages, the last one empty."""
    texts = {"a": "a", "b": "b", "c": ""}
    return [NodeWithScore(node=TextNode(id_=name, text=text), score=0.1)
            for name, text in texts.items()]


class FakeRankClient:
    """Stands in for the async Discovery Engine client: records the request, ranks c, a."""

    def __init__(self) -> None:
        self.request: Any = None
        self.timeout: float | None = None

    def ranking_config_path(self, *, project: str, location: str, ranking_config: str) -> str:
        """Build the resource name the way the real client does."""
        return f"projects/{project}/locations/{location}/rankingConfigs/{ranking_config}"

    async def rank(self, *, request: Any, **options: Any) -> SimpleNamespace:
        """Record the call and return two scored records, best first."""
        self.request, self.timeout = request, options["timeout"]
        records = [SimpleNamespace(id="2", score=0.9), SimpleNamespace(id="0", score=0.4)]
        return SimpleNamespace(records=records)


@pytest.mark.anyio
async def test_sends_the_query_and_returns_nodes_in_the_models_order(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The request carries config, model, query, top_n and texts; results follow the scores."""
    fake = FakeRankClient()
    monkeypatch.setattr(reranker, "_client", lambda: fake)
    rerank = AsyncVertexRerank(project="p", model="m", top_n=2, timeout_s=5)
    ranked = await rerank.apostprocess_nodes(_nodes(), query_str="Q?")
    assert [(n.node.node_id, n.score) for n in ranked] == [("c", 0.9), ("a", 0.4)]
    request = fake.request
    assert request.ranking_config.endswith("/global/rankingConfigs/default_ranking_config")
    assert (request.model, request.query, request.top_n) == ("m", "Q?", 2)
    assert [(r.id, r.content) for r in request.records] == [("0", "a"), ("1", "b"), ("2", ".")]
    assert fake.timeout == 5
