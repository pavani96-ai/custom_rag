"""Verify the Vertex embedding request, retries, and errors without a live service."""

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from app.config.settings import Settings
from app.exception_handling.exceptions import EmbeddingError
from app.rag.providers import embedder as embedder_module
from app.rag.providers.embedder import VertexEmbedder

SIZE = 512


class FakeModels:
    """Stands in for client.models and client.aio.models: fails a set number of times."""

    def __init__(self, failures: int = 0, error: Exception | None = None, size: int = SIZE) -> None:
        self.calls: list[dict[str, Any]] = []
        self._failures = failures
        self._error = error
        self._size = size

    def _reply(self, **request: Any) -> SimpleNamespace:
        """Record the request, raise while failures remain, else return one vector per text."""
        self.calls.append(request)
        if len(self.calls) <= self._failures and self._error is not None:
            raise self._error
        values = [SimpleNamespace(values=[0.1 * (i + 1)] * self._size)
                  for i, _ in enumerate(request["contents"])]
        return SimpleNamespace(embeddings=values)

    def embed_content(self, **request: Any) -> SimpleNamespace:
        """Sync call."""
        return self._reply(**request)

    async def aembed_content(self, **request: Any) -> SimpleNamespace:
        """Async call."""
        return self._reply(**request)


def _embedder(monkeypatch, models: FakeModels, task: str = "document") -> VertexEmbedder:  # type: ignore[no-untyped-def]
    """Build an embedder whose Vertex client is the fake, with no wait between retries."""
    aio = SimpleNamespace(models=SimpleNamespace(embed_content=models.aembed_content))
    client = SimpleNamespace(models=models, aio=aio)
    monkeypatch.setattr(embedder_module, "_client", lambda *args: client)
    settings = Settings(google_cloud_project="p", embedding_retry_base_s=0)
    return VertexEmbedder(settings, task)  # type: ignore[arg-type]


def test_embed_sends_task_size_and_keeps_input_order(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Each task has its own Gemini task type; the size is set; vectors keep input order."""
    for task, task_type in (("document", "RETRIEVAL_DOCUMENT"), ("query", "RETRIEVAL_QUERY")):
        models = FakeModels()
        vectors = _embedder(monkeypatch, models, task).embed(["first", "second"])
        request = models.calls[0]
        assert [v[0] for v in vectors] == pytest.approx([0.1, 0.2])
        assert request["contents"] == ["first", "second"]
        assert request["model"] == "gemini-embedding-001"
        assert request["config"].task_type == task_type
        assert request["config"].output_dimensionality == SIZE


def test_embed_retries_a_rate_limit_and_fails_on_a_wrong_size(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A 429 is retried; a reply with the wrong vector size is an EmbeddingError."""
    limited = FakeModels(failures=2, error=errors.ClientError(429, {"error": {"message": "x"}}))
    assert len(_embedder(monkeypatch, limited).embed(["a"])) == 1
    assert len(limited.calls) == 3
    with pytest.raises(EmbeddingError):
        _embedder(monkeypatch, FakeModels(size=8)).embed(["a"])


@pytest.mark.anyio
async def test_aembed_retries_a_timeout_and_gives_up_after_the_attempts(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The async path retries a timeout, then raises EmbeddingError once attempts are used."""
    flaky = FakeModels(failures=1, error=TimeoutError())
    assert len(await _embedder(monkeypatch, flaky).aembed(["a"])) == 1
    assert len(flaky.calls) == 2
    down = FakeModels(failures=99, error=errors.ServerError(503, {"error": {"message": "x"}}))
    with pytest.raises(EmbeddingError):
        await _embedder(monkeypatch, down).aembed(["a"])
    assert len(down.calls) == 4


def test_embed_needs_a_project() -> None:
    """Without GOOGLE_CLOUD_PROJECT the embedder says so instead of calling Vertex."""
    with pytest.raises(EmbeddingError):
        VertexEmbedder(Settings(google_cloud_project=""), "query").embed(["a"])
