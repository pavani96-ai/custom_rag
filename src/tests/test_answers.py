"""Check that answers cite passages from the existing retrieval pipeline."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from async_fakes import aresult
from llama_index.core.schema import NodeWithScore
from route_patches import patch_routes

from app.api import auth
from app.api import routes as answers
from app.api.routes import Passage
from app.config.settings import Settings
from app.rag.retrieval import retrieval
from app.schema.models import AskIn, GeneratedAnswer

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def member_of_collection(monkeypatch):  # type: ignore[no-untyped-def]
    """Treat the caller as an owner, so handlers called directly skip the database check."""
    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )


async def test_answer_resolves_citation_to_passage(monkeypatch) -> None:
    passage = Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="guide.pdf", page=2,
        text="Internal company memos are generally sensitive.", score=0.9,
    )
    duplicate = passage.model_copy(update={"chunk_id": uuid4(), "document_id": uuid4()})
    other = passage.model_copy(
        update={"chunk_id": uuid4(), "text": "An unrelated passage.", "score": 1.0}
    )

    async def search(_conn, _collection, body, _embedder, _settings):
        assert body.top_k == 40
        return [other, passage, duplicate]

    async def rerank(nodes, query, top_n, _settings):  # type: ignore[no-untyped-def]
        assert top_n == 20
        assert [node.node.get_content() for node in nodes] == [other.text, passage.text]
        return [
            NodeWithScore(node=nodes[1].node, score=0.98),
            NodeWithScore(node=nodes[0].node, score=0.1),
        ]

    patch_routes(monkeypatch, "list_datasets", aresult(lambda conn, cid: []))
    patch_routes(monkeypatch, "ready_documents", aresult(lambda conn, cid: []))
    patch_routes(monkeypatch, "search_passages", search)
    monkeypatch.setattr(retrieval, "_run_rerank", rerank)
    client = Mock()
    client.achat = AsyncMock(return_value=SimpleNamespace(
        message=SimpleNamespace(
            content=json.dumps(
                {"answer": "Internal memos are generally sensitive [1].", "source_ids": [1]}
            )
        )
    ))
    patch_routes(monkeypatch, "build_llm", lambda settings, **kwargs: client)
    patch_routes(monkeypatch, "collection_prompt_settings", aresult(
        lambda conn, cid: {"format": "bullets"}
    )
    )

    result = await answers.ask_collection(
        uuid4(), AskIn(query="Are internal memos sensitive?"), Mock(), Mock(),
        include_contexts=True, settings=Settings(
            google_cloud_project="test", neighbor_chunks=0, neighbor_chunks_multihop=0
        ),
    )

    assert result.answer == "Internal memos are generally sensitive."
    assert result.sources[0].passage == passage
    assert result.sources[0].source_id == 1
    assert result.sources[0].rerank_score == 0.98
    assert [item.passage for item in result.retrieved_contexts] == [passage, other]
    messages = client.achat.call_args.args[0]
    assert json.loads(messages[1].content)["passages"][0]["text"] == passage.text
    assert "bulleted list" in messages[0].content
    config = client.achat.call_args.kwargs["generation_config"]
    assert config["response_schema"] is GeneratedAnswer
