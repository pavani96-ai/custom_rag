"""Embedding model on Vertex AI (Gemini embeddings), through the google-genai client.

The worker uses the sync calls and the API's request path the async ones. Both retry a rate
limit, a server error, or a timeout with `app/utils/retry.py`.
"""

from functools import cache
from typing import Literal, Protocol

import aiohttp
import httpx
from fastapi import Depends
from google import genai
from google.auth.exceptions import GoogleAuthError
from google.genai import errors, types

from app.config.settings import Settings, get_settings
from app.exception_handling.exceptions import EmbeddingError
from app.observability import metrics
from app.utils.retry import awith_backoff, with_backoff

VERTEX_EMBEDDING_PROVIDER = "vertex_embedding"
# Gemini embedding task types: passages are stored with one, questions are searched with the other.
TASK_TYPES = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}
EMBED_ERRORS = (
    errors.APIError, GoogleAuthError, httpx.RequestError, aiohttp.ClientError, TimeoutError,
)
RATE_LIMITED = 429


class Embedder(Protocol):
    """Turns texts into fixed-size vectors."""

    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, in order."""
        ...

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, in order, without blocking the event loop."""
        ...


@cache
def _client(project: str, location: str, timeout_ms: int) -> genai.Client:
    """Return one Vertex AI client per project, location and timeout, shared by every embedder."""
    return genai.Client(
        vertexai=True, project=project, location=location,
        http_options=types.HttpOptions(api_version="v1", timeout=timeout_ms),
    )


class VertexEmbedder:
    """Embed passages ("document") or questions ("query") with a Gemini embedding model."""

    def __init__(
        self, settings: Settings, task: Literal["document", "query"],
        vector_property: str = "embedding",
    ) -> None:
        """Keep the model, vector size, retry limits, and the task type for this embedder.

        vector_property is the chunk property the vectors are stored under (the collection's
        embedding profile; see providers/profiles.py).
        """
        self.vector_property = vector_property
        self.dimension = settings.embedding_dimension
        self._settings = settings
        self._config = types.EmbedContentConfig(
            task_type=TASK_TYPES[task], output_dimensionality=self.dimension
        )

    def _vertex_client(self) -> genai.Client:
        """Return the shared client, or raise EmbeddingError when no project is set."""
        settings = self._settings
        if not settings.google_cloud_project:
            raise EmbeddingError("Set GOOGLE_CLOUD_PROJECT and Vertex AI credentials.")
        return _client(
            settings.google_cloud_project, settings.embedding_location,
            settings.embedding_timeout_ms,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in order. Raises EmbeddingError on any failure."""
        if not texts:
            return []
        client = self._vertex_client()
        try:
            response = with_backoff(
                lambda: client.models.embed_content(
                    model=self._settings.embedding_model, contents=texts, config=self._config
                ),
                self._settings.embedding_retry_attempts, self._settings.embedding_retry_base_s,
                on_retry=_count_retry,
            )
        except EMBED_ERRORS as error:
            metrics.record_provider_error(VERTEX_EMBEDDING_PROVIDER, error)
            raise EmbeddingError("Vertex embedding request failed.") from error
        return self._vectors(response, len(texts))

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        """Async twin of embed (the API's request path). Raises EmbeddingError on any failure."""
        if not texts:
            return []
        client = self._vertex_client()
        try:
            response = await awith_backoff(
                lambda: client.aio.models.embed_content(
                    model=self._settings.embedding_model, contents=texts, config=self._config
                ),
                self._settings.embedding_retry_attempts, self._settings.embedding_retry_base_s,
                on_retry=_count_retry,
            )
        except EMBED_ERRORS as error:
            metrics.record_provider_error(VERTEX_EMBEDDING_PROVIDER, error)
            raise EmbeddingError("Vertex embedding request failed.") from error
        return self._vectors(response, len(texts))

    def _vectors(self, response: types.EmbedContentResponse, expected: int) -> list[list[float]]:
        """Return the response's vectors in order, or raise when the count or size is wrong."""
        vectors = [list(item.values or []) for item in response.embeddings or []]
        if len(vectors) != expected or any(len(v) != self.dimension for v in vectors):
            raise EmbeddingError("Vertex embedding reply had the wrong number or size of vectors.")
        return vectors


def _count_retry(error: Exception) -> None:
    """Count an embedding call that is about to be retried, and a rate limit among them."""
    if getattr(error, "code", None) == RATE_LIMITED:
        metrics.record_rate_limited(VERTEX_EMBEDDING_PROVIDER)
    metrics.record_provider_retry(VERTEX_EMBEDDING_PROVIDER)


def get_embedder(settings: Settings = Depends(get_settings)) -> Embedder:
    """Return the query embedder for the current settings. Used as a FastAPI dependency."""
    return VertexEmbedder(settings, "query")
