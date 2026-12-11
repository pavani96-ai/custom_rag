"""Vertex AI ranking API (Discovery Engine) as an async LlamaIndex postprocessor.

The request path must not block the event loop, so this uses the library's async gRPC client
behind the usual `BaseNodePostprocessor` interface.
"""

import asyncio
from weakref import WeakKeyDictionary

from google.cloud import discoveryengine_v1 as discoveryengine
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

VERTEX_RANK_PROVIDER = "vertex_rank"
RANKING_LOCATION = "global"
RANKING_CONFIG = "default_ranking_config"
# The API refuses a record with no text, so an empty passage is sent as one character.
EMPTY_RECORD = "."

# One client per event loop: a gRPC async channel belongs to the loop that opened it.
_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, discoveryengine.RankServiceAsyncClient] = (
    WeakKeyDictionary()
)


def _client() -> discoveryengine.RankServiceAsyncClient:
    """Return the running loop's ranking client, opening it on first use."""
    loop = asyncio.get_running_loop()
    if loop not in _clients:
        _clients[loop] = discoveryengine.RankServiceAsyncClient()
    return _clients[loop]


class AsyncVertexRerank(BaseNodePostprocessor):
    """Rank nodes against the query with Vertex AI's ranking model, without blocking the loop."""

    project: str
    model: str
    top_n: int
    timeout_s: float = 30.0

    @classmethod
    def class_name(cls) -> str:
        """Return the postprocessor's name."""
        return "AsyncVertexRerank"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Refuse a sync call: this postprocessor exists to keep the request path off threads."""
        raise NotImplementedError("AsyncVertexRerank is async only; use apostprocess_nodes")

    async def _apostprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Return the top_n nodes by the ranking model's score.

        Raises google.api_core errors on an API failure; their `code` lets
        app.utils.retry.retryable tell a rate limit or timeout from a bad request.
        """
        if query_bundle is None:
            raise ValueError("Missing query bundle in extra info.")
        if not nodes:
            return []
        client = _client()
        request = discoveryengine.RankRequest(
            ranking_config=client.ranking_config_path(
                project=self.project, location=RANKING_LOCATION, ranking_config=RANKING_CONFIG
            ),
            model=self.model, top_n=self.top_n, query=query_bundle.query_str,
            records=[
                discoveryengine.RankingRecord(
                    id=str(index),
                    content=node.node.get_content(metadata_mode=MetadataMode.EMBED)
                    or EMPTY_RECORD,
                )
                for index, node in enumerate(nodes)
            ],
            ignore_record_details_in_response=True,
        )
        response = await client.rank(request=request, timeout=self.timeout_s)
        return [
            NodeWithScore(node=nodes[int(record.id)].node, score=record.score)
            for record in response.records
        ]
