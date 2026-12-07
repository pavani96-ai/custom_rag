"""Verify the Jina embedding request and response without a live key."""

import pytest
import requests
from pydantic import SecretStr

from app.config.settings import Settings
from app.exception_handling.exceptions import EmbeddingError
from app.rag.providers.embedder import JinaEmbedder


class FakeResponse:
    """Stands in for a requests response with a JSON body."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def json(self) -> dict:
        """Return the canned JSON payload."""
        return self._payload


@pytest.mark.parametrize("task", ["retrieval.passage", "retrieval.query"])
def test_jina_embedder_sends_task_and_keeps_input_order(monkeypatch, task) -> None:
    """Each request names its retrieval task and vectors come back in input order."""
    seen: dict = {}

    def post(session, url, *, json, **kwargs):  # type: ignore[no-untyped-def]
        seen.update(url=url, body=json, auth=session.headers["Authorization"])
        return FakeResponse(
            {
                "data": [
                    {"index": 1, "embedding": [0.2] * 512},
                    {"index": 0, "embedding": [0.1] * 512},
                ]
            }
        )

    monkeypatch.setattr(requests.Session, "post", post)
    embedder = JinaEmbedder(Settings(jina_api_key=SecretStr("test-key")), task)
    vectors = embedder.embed(["first", "second"])
    assert vectors == [[0.1] * 512, [0.2] * 512]
    assert seen["url"].endswith("/embeddings")
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["task"] == task
    assert seen["body"]["dimensions"] == 512
    assert seen["body"]["input"] == ["first", "second"]


def test_missing_key_only_errors_when_embedding_is_needed() -> None:
    """Empty input needs no key, but any text fails fast without a key."""
    embedder = JinaEmbedder(Settings(jina_api_key=SecretStr("")), "retrieval.passage")
    assert embedder.embed([]) == []
    with pytest.raises(EmbeddingError, match="JINA_API_KEY"):
        embedder.embed(["some text"])


class RateLimitedModel:
    """Fails with Jina's rate-limit message a set number of times, then returns vectors."""

    def __init__(self, failures: int) -> None:
        self.calls = 0
        self._failures = failures

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        """Raise the rate-limit error until the failures are used up."""
        self.calls += 1
        if self.calls <= self._failures:
            raise RuntimeError("Token rate limit exceeded: 103,098/100,000 tokens per minute.")
        return [[0.1] * 512 for _ in texts]


def test_rate_limit_is_retried_after_waiting(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A rate-limit error waits and retries, and the vectors are returned once it clears."""
    waits: list[float] = []
    monkeypatch.setattr("app.rag.providers.embedder.time.sleep", waits.append)
    embedder = JinaEmbedder(Settings(jina_api_key=SecretStr("test-key")), "retrieval.passage")
    model = RateLimitedModel(failures=2)
    embedder._model = model
    assert embedder.embed(["a"]) == [[0.1] * 512]
    assert model.calls == 3
    assert len(waits) == 2


def test_rate_limit_gives_up_after_the_retry_budget(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Persistent rate limiting ends in EmbeddingError after the last attempt."""
    monkeypatch.setattr("app.rag.providers.embedder.time.sleep", lambda seconds: None)
    embedder = JinaEmbedder(Settings(jina_api_key=SecretStr("test-key")), "retrieval.passage")
    model = RateLimitedModel(failures=99)
    embedder._model = model
    with pytest.raises(EmbeddingError):
        embedder.embed(["a"])
    assert model.calls == 3


def test_rate_limit_attempts_and_wait_come_from_settings(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """EMBED_RATE_LIMIT_ATTEMPTS and EMBED_RATE_LIMIT_WAIT_S set the retry budget and wait."""
    waits: list[float] = []
    monkeypatch.setattr("app.rag.providers.embedder.time.sleep", waits.append)
    settings = Settings(
        jina_api_key=SecretStr("test-key"), embed_rate_limit_attempts=2, embed_rate_limit_wait_s=5
    )
    embedder = JinaEmbedder(settings, "retrieval.passage")
    model = RateLimitedModel(failures=99)
    embedder._model = model
    with pytest.raises(EmbeddingError):
        embedder.embed(["a"])
    assert model.calls == 2
    assert waits == [5]


def test_other_runtime_errors_are_not_retried(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Errors that are not rate limits fail on the first attempt without waiting."""
    waits: list[float] = []
    monkeypatch.setattr("app.rag.providers.embedder.time.sleep", waits.append)
    embedder = JinaEmbedder(Settings(jina_api_key=SecretStr("test-key")), "retrieval.passage")

    class BrokenModel:
        def get_text_embedding_batch(self, texts):  # type: ignore[no-untyped-def]
            raise RuntimeError("invalid api key")

    embedder._model = BrokenModel()
    with pytest.raises(EmbeddingError):
        embedder.embed(["a"])
    assert waits == []
