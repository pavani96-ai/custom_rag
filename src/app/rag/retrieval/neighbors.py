"""Add the chunks next to the best reranked passages, so a passage is not cut off mid-thought.

A NeighborPostprocessor is a LlamaIndex node postprocessor. For the NEIGHBOR_TOP_N best nodes it
fetches the chunks NEIGHBOR_CHUNKS positions before and after (by `chunk_index`, in the same
document) from the chunk index and places them next to their passage, in document order. It stops
adding at ANSWER_CONTEXT_MAX_CHARS of text. Neighbors are real chunks, so citations to them are
validated like any other passage.
"""

from contextlib import closing
from typing import Any

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from opensearchpy import OpenSearch
from pydantic import ConfigDict

from app.config.settings import Settings
from app.observability.langfuse_tracing import record_step
from app.observability.tracing import timed_stage
from app.rag.storage.vectorstore import load_neighbors

DOCUMENT_KEY = "source_document_id"


class NeighborPostprocessor(BaseNodePostprocessor):
    """Place each top node's neighboring chunks next to it, within the answer text budget."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    settings: Settings

    @classmethod
    def class_name(cls) -> str:
        """Return the postprocessor's name."""
        return "NeighborPostprocessor"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Return the nodes with neighbors added beside the NEIGHBOR_TOP_N best."""
        window = self.settings.neighbor_chunks
        if window == 0 or not nodes:
            return nodes
        top = nodes[: self.settings.neighbor_top_n]
        with timed_stage("neighbors"):
            record_step(input={"passages": len(top), "window": window})
            found = self._fetch(_wanted(top, nodes, window))
            merged = self._merge(nodes, found, window)
            record_step(output={"added": len(merged) - len(nodes)})
        return merged

    def _fetch(self, wanted: dict[str, set[int]]) -> dict[tuple[str, int], NodeWithScore]:
        """Load the wanted chunks, one query per document, keyed by (document, position)."""
        found: dict[tuple[str, int], NodeWithScore] = {}
        if not wanted:
            return found
        with closing(OpenSearch(hosts=[self.settings.opensearch_url], timeout=30)) as client:
            for document_id, positions in wanted.items():
                sources = load_neighbors(client, document_id, sorted(positions), self.settings)
                for source in sources:
                    node = self._node(source)
                    found[(document_id, int(node.metadata["chunk_index"]))] = NodeWithScore(
                        node=node, score=0.0
                    )
        return found

    def _node(self, source: dict[str, Any]) -> TextNode:
        """Build a node from one chunk's stored document."""
        metadata = source["metadata"]
        return TextNode(
            id_=metadata["chunk_id"],
            text=source.get(self.settings.opensearch_text_field, ""),
            metadata=metadata,
        )

    def _merge(
        self,
        nodes: list[NodeWithScore],
        found: dict[tuple[str, int], NodeWithScore],
        window: int,
    ) -> list[NodeWithScore]:
        """Put each top node's found neighbors around it, while the text budget allows."""
        seen = {node.node.node_id for node in nodes}
        used = sum(len(node.node.get_content()) for node in nodes)
        cap = self.settings.answer_context_max_chars
        merged: list[NodeWithScore] = []
        for rank, node in enumerate(nodes):
            document_id, position = _where(node)
            before, after = [], []
            if rank < self.settings.neighbor_top_n and position is not None:
                for offset in range(1, window + 1):
                    before.insert(0, found.get((document_id, position - offset)))
                    after.append(found.get((document_id, position + offset)))
            for neighbor in [*before, node, *after]:
                if neighbor is None:
                    continue
                if neighbor is not node:
                    size = len(neighbor.node.get_content())
                    if neighbor.node.node_id in seen or used + size > cap:
                        continue
                    seen.add(neighbor.node.node_id)
                    used += size
                    neighbor = NodeWithScore(node=neighbor.node, score=node.get_score())
                merged.append(neighbor)
        return merged


def _where(node: NodeWithScore) -> tuple[str, int | None]:
    """Return the node's document ID and chunk position (None when it has no position)."""
    metadata = node.node.metadata
    position = metadata.get("chunk_index")
    return str(metadata.get(DOCUMENT_KEY, "")), None if position is None else int(position)


def _wanted(
    top: list[NodeWithScore], nodes: list[NodeWithScore], window: int
) -> dict[str, set[int]]:
    """Return the positions to fetch per document, leaving out chunks already in the nodes."""
    have = {_where(node) for node in nodes}
    wanted: dict[str, set[int]] = {}
    for node in top:
        document_id, position = _where(node)
        if position is None:
            continue
        for offset in range(-window, window + 1):
            if offset and (document_id, position + offset) not in have:
                wanted.setdefault(document_id, set()).add(position + offset)
    return wanted
