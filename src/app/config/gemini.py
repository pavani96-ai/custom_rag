"""Build a Gemini chat model (Vertex AI or an API key): the one place both the RAG and the
QueryMesh agents get one, so they cannot drift apart.

The SDK retries a passing failure (GENERATION_RETRY_ATTEMPTS in all), so no call site loops.
"""

from google.genai import types
from llama_index.llms.google_genai import GoogleGenAI

from app.config.settings import Settings
from app.utils.retry import RETRY_STATUS


class ModelNotConfiguredError(Exception):
    """Neither a Gemini API key nor a Vertex AI project is set."""


def retry_options(settings: Settings) -> types.HttpRetryOptions:
    """Return the SDK retry rule for a Gemini call: the same statuses as app.utils.retry."""
    return types.HttpRetryOptions(
        attempts=settings.generation_retry_attempts, initial_delay=settings.generation_retry_base_s,
        max_delay=settings.generation_retry_max_s, http_status_codes=sorted(RETRY_STATUS),
    )


def build_gemini(
    settings: Settings, model: str, generation_config: types.GenerateContentConfig | None,
    timeout_ms: int | None = None,
) -> GoogleGenAI:
    """Return a Gemini chat model with the retry rule, timeout, and generation config set.

    Uses Vertex AI when GEMINI_VERTEX is true or no API key is set (a project is then required),
    otherwise the API key (Google AI Studio). timeout_ms overrides GENERATION_TIMEOUT_MS (Vertex
    also enforces it on its side, as a 504). Raises ModelNotConfiguredError when neither is set.
    """
    options = types.HttpOptions(
        api_version="v1", timeout=timeout_ms or settings.generation_timeout_ms,
        retry_options=retry_options(settings),
    )
    key = settings.gemini_api_key.get_secret_value().strip()
    if key and not settings.gemini_vertex:
        return GoogleGenAI(
            model=model, api_key=key, http_options=options, generation_config=generation_config
        )
    if settings.google_cloud_project:
        vertex = {
            "project": settings.google_cloud_project, "location": settings.google_cloud_location,
        }
        return GoogleGenAI(
            model=model, vertexai_config=vertex, http_options=options,
            generation_config=generation_config,
        )
    raise ModelNotConfiguredError(
        "Set GOOGLE_CLOUD_PROJECT and Vertex AI credentials, or GEMINI_API_KEY."
    )
