"""Application settings. The only module that reads environment variables.

Each field names its environment variable in validation_alias, so the .env keys stay the same
as before. Attribute names stay lowercase; populate_by_name lets code and tests pass them too.
"""

from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ThinkingLevel = Literal["minimal", "low", "medium", "high"]


class Settings(BaseSettings):
    """Configuration shared by the API and the Celery worker."""

    # .env at the repo root, read when running from the root or services/api. Missing files
    # are skipped and real environment variables win. extra="ignore" lets .env hold other keys.
    model_config = SettingsConfigDict(
        env_file=(".env", "../../.env"), extra="ignore", populate_by_name=True
    )

    # ---------------------------------------------------------------------------------------
    # Runtime: where the app runs, logging, and the service addresses it connects to
    # ---------------------------------------------------------------------------------------
    app_mode: str = Field("local", validation_alias="APP_MODE")
    # Local Prometheus port. Each worker child serves this port plus its pool index.
    metrics_port: int = Field(9464, validation_alias="METRICS_PORT")
    log_level: str = Field("INFO", validation_alias="LOG_LEVEL")
    redis_url: str = Field("redis://localhost:6379/0", validation_alias="REDIS_URL")
    database_url: str = Field("", validation_alias="DATABASE_URL")
    # Read-only role used to run dataset queries. Migration 0007 creates rag_readonly (NOLOGIN).
    readonly_database_url: str = Field("", validation_alias="READONLY_DATABASE_URL")
    opensearch_url: str = Field("http://localhost:9200", validation_alias="OPENSEARCH_URL")
    # Comma-separated browser origins allowed to call the API (CORS).
    web_origins: str = Field(
        "http://127.0.0.1:3000,http://localhost:3000", validation_alias="WEB_ORIGINS"
    )
    # Base URL of the running API that the eval script queries. Compose sets it to http://api:8000.
    eval_api_base_url: str = Field("http://localhost:8000", validation_alias="EVAL_API_BASE_URL")
    # Local development only: requests without a sign-in token act as the dev fixture user
    # (0002). Ignored in cloud mode, where every request needs a verified Google token.
    dev_user_id: UUID = Field(
        UUID("00000000-0000-4000-8000-000000000001"), validation_alias="DEV_USER_ID"
    )
    allow_dev_user: bool = Field(True, validation_alias="ALLOW_DEV_USER")
    # OAuth client ID of the web app. Google ID tokens must be issued for this audience.
    google_oauth_client_id: str = Field("", validation_alias="GOOGLE_OAUTH_CLIENT_ID")

    # ---------------------------------------------------------------------------------------
    # Storage: local folder for originals, and Google Cloud project settings
    # ---------------------------------------------------------------------------------------
    local_storage_path: str = Field("data/storage", validation_alias="LOCAL_STORAGE_PATH")
    google_cloud_project: str = Field("", validation_alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field("global", validation_alias="GOOGLE_CLOUD_LOCATION")
    # Document AI OCR reads PDFs that Docling finds no text in. An empty processor ID turns it off.
    document_ai_location: str = Field("us", validation_alias="DOCUMENT_AI_LOCATION")
    document_ai_processor_id: str = Field("", validation_alias="DOCUMENT_AI_PROCESSOR_ID")

    # ---------------------------------------------------------------------------------------
    # Upload rules: size limit and the comma-separated file extensions accepted for indexing
    # ---------------------------------------------------------------------------------------
    max_upload_bytes: int = Field(50 * 1024 * 1024, validation_alias="MAX_UPLOAD_BYTES")
    # Total size of all files in one upload request. Over the limit, nothing in the batch is stored.
    max_batch_bytes: int = Field(100 * 1024 * 1024, validation_alias="MAX_BATCH_BYTES")
    allowed_extensions: str = Field(
        "pdf,docx,pptx,xlsx,xls,csv,txt,md,epub,json,html,png,jpg,jpeg",
        validation_alias="ALLOWED_EXTENSIONS",
    )
    # Most originals one ingest request may queue at once.
    max_batch_files: int = Field(50, validation_alias="MAX_BATCH_FILES")
    # Structured sheets over these limits fail the import instead of being cut short.
    max_dataset_rows: int = Field(200_000, validation_alias="MAX_DATASET_ROWS")
    max_dataset_columns: int = Field(200, validation_alias="MAX_DATASET_COLUMNS")

    # ---------------------------------------------------------------------------------------
    # Request IDs: longest accepted length and the characters a client ID may use
    # ---------------------------------------------------------------------------------------
    request_id_max_length: int = Field(64, validation_alias="REQUEST_ID_MAX_LENGTH")
    request_id_pattern: str = Field(r"^[A-Za-z0-9_-]+$", validation_alias="REQUEST_ID_PATTERN")

    # ---------------------------------------------------------------------------------------
    # Ingest chunking: sizes in characters, and the embedding batch size per Jina request
    # ---------------------------------------------------------------------------------------
    chunk_chars: int = Field(800, validation_alias="CHUNK_CHARS")
    chunk_overlap_chars: int = Field(100, validation_alias="CHUNK_OVERLAP_CHARS")
    embed_batch_size: int = Field(32, validation_alias="EMBED_BATCH_SIZE")
    # Docling HybridChunker: token budget per chunk and the tokenizer model that counts tokens
    docling_max_tokens: int = Field(512, validation_alias="DOCLING_MAX_TOKENS")
    docling_tokenizer: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2", validation_alias="DOCLING_TOKENIZER"
    )

    # ---------------------------------------------------------------------------------------
    # Jina: API key, the embedding and rerank models, and the embedding vector size
    # ---------------------------------------------------------------------------------------
    jina_api_key: SecretStr = Field(SecretStr(""), validation_alias="JINA_API_KEY")
    jina_embedding_model: str = Field(
        "jina-embeddings-v5-text-small", validation_alias="JINA_EMBEDDING_MODEL"
    )
    # Vector size of the chunk index. Changing it needs a new index name and a re-ingest.
    jina_embedding_dimension: int = Field(512, validation_alias="JINA_EMBEDDING_DIMENSION")
    jina_rerank_model: str = Field("jina-reranker-v3.5", validation_alias="JINA_RERANK_MODEL")

    # ---------------------------------------------------------------------------------------
    # OpenSearch chunk index layout. Changing any of these needs a new index name and re-ingest
    # ---------------------------------------------------------------------------------------
    opensearch_index_name: str = Field(
        "chunks_jina_v5_512_v2", validation_alias="OPENSEARCH_INDEX_NAME"
    )
    opensearch_text_field: str = Field("text", validation_alias="OPENSEARCH_TEXT_FIELD")
    opensearch_embedding_field: str = Field(
        "embedding", validation_alias="OPENSEARCH_EMBEDDING_FIELD"
    )
    opensearch_space_type: str = Field("cosinesimil", validation_alias="OPENSEARCH_SPACE_TYPE")
    opensearch_engine: str = Field("lucene", validation_alias="OPENSEARCH_ENGINE")
    opensearch_hnsw_ef_construction: int = Field(
        256, validation_alias="OPENSEARCH_HNSW_EF_CONSTRUCTION"
    )
    opensearch_hnsw_m: int = Field(48, validation_alias="OPENSEARCH_HNSW_M")

    # ---------------------------------------------------------------------------------------
    # Gemini: API key and models for answers and the offline eval judge
    # ---------------------------------------------------------------------------------------
    gemini_api_key: SecretStr = Field(SecretStr(""), validation_alias="GEMINI_API_KEY")
    # Call Gemini through Vertex AI in GOOGLE_CLOUD_PROJECT even when GEMINI_API_KEY is set.
    # Credentials come from GOOGLE_APPLICATION_CREDENTIALS (or Workload Identity in GKE).
    gemini_vertex: bool = Field(False, validation_alias="GEMINI_VERTEX")
    # OpenRouter serves non-Gemini models (model names starting with "openrouter/").
    openrouter_api_key: SecretStr = Field(SecretStr(""), validation_alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        "https://openrouter.ai/api/v1", validation_alias="OPENROUTER_BASE_URL"
    )
    # Longest reply of one OpenRouter call; the client's default (256) cuts off SQL and plans.
    openrouter_max_tokens: int = Field(
        4096, ge=256, le=32_768, validation_alias="OPENROUTER_MAX_TOKENS"
    )
    # RAG query engine: the model that writes answers in /collections/{id}/ask.
    gemini_model: str = Field("gemini-3.5-flash", validation_alias="GEMINI_MODEL")
    # Small, cheap model for conversation summaries. Summaries never need the answer model.
    gemini_summary_model: str = Field(
        "gemini-3.5-flash-lite", validation_alias="GEMINI_SUMMARY_MODEL"
    )
    # Offline eval judge: writes eval questions and grades answers. Differs from gemini_model.
    gemini_judge_model: str = Field("gemini-4-hydrogen", validation_alias="GEMINI_JUDGE_MODEL")
    # Langfuse: eval datasets, runs, and scores (make eval-sql), and API traces when
    # LANGFUSE_TRACING_ENABLED is true. Traces carry questions, passages, and table rows.
    langfuse_tracing_enabled: bool = Field(False, validation_alias="LANGFUSE_TRACING_ENABLED")
    langfuse_environment: str = Field(
        "development", validation_alias="LANGFUSE_TRACING_ENVIRONMENT"
    )
    langfuse_public_key: str = Field("", validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr = Field(SecretStr(""), validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url: str = Field(
        "https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL"
    )
    # TypeSafe AI decision model: picks hybrid, sql, summary, or multistep.
    typesafe_api_key: SecretStr = Field(SecretStr(""), validation_alias="TYPESAFE_API_KEY")
    typesafe_router_model: str = Field("jev-latest", validation_alias="TYPESAFE_ROUTER_MODEL")
    # Answer model call timeout, in milliseconds.
    generation_timeout_ms: int = Field(30_000, validation_alias="GENERATION_TIMEOUT_MS")
    # USD per million tokens for the answer model. Left at 0, tokens are counted but not priced.
    gemini_input_price_per_mtok: float = Field(0.0, validation_alias="GEMINI_INPUT_PRICE_PER_MTOK")
    gemini_output_price_per_mtok: float = Field(
        0.0, validation_alias="GEMINI_OUTPUT_PRICE_PER_MTOK"
    )
    # USD per million tokens per model, as JSON: {"model": [input, output]}. Covers every model
    # call (router, rewrite, planner, SQL, answers). A model missing here costs 0, except
    # GEMINI_MODEL, which falls back to the GEMINI_*_PRICE_PER_MTOK pair.
    llm_prices_per_mtok: dict[str, tuple[float, float]] = Field(
        default_factory=dict, validation_alias="LLM_PRICES_PER_MTOK"
    )
    # Token budget for recent chat turns in the prompt. Older turns are summarized past it.
    chat_memory_token_limit: int = Field(1500, validation_alias="CHAT_MEMORY_TOKEN_LIMIT")

    # ---------------------------------------------------------------------------------------
    # Retrieval: weights for merging vector and BM25 result lists (scores rescaled to 0..1)
    # ---------------------------------------------------------------------------------------
    retrieval_vector_weight: float = Field(0.3, validation_alias="RETRIEVAL_VECTOR_WEIGHT")
    retrieval_keyword_weight: float = Field(0.7, validation_alias="RETRIEVAL_KEYWORD_WEIGHT")
    # Most chunks the summary route loads for one question. Each chunk adds LLM calls.
    summary_max_chunks: int = Field(200, validation_alias="SUMMARY_MAX_CHUNKS")
    # Chunks per extraction call in the summary map step, and how many calls run at once.
    summary_map_batch: int = Field(10, validation_alias="SUMMARY_MAP_BATCH")
    summary_map_workers: int = Field(4, validation_alias="SUMMARY_MAP_WORKERS")
    # Extra attempts when model-written table code fails: the error goes back to the model.
    table_query_retries: int = Field(2, ge=0, le=3, validation_alias="TABLE_QUERY_RETRIES")
    # Time limit for one model-written SQL query on the in-memory DuckDB copy of a table.
    table_sql_timeout_ms: int = Field(
        15_000, ge=1000, le=120_000, validation_alias="TABLE_SQL_TIMEOUT_MS"
    )
    # Most sub-questions the plan-and-execute pipeline runs for one question.
    plan_max_steps: int = Field(4, ge=1, le=6, validation_alias="PLAN_MAX_STEPS")
    # Model for the plan, value-extraction, and final-answer calls. Empty means GEMINI_MODEL.
    plan_model: str = Field("", validation_alias="PLAN_MODEL")
    # Model per stage, overriding PLAN_MODEL; empty means PLAN_MODEL. A plain name is a Gemini
    # model; "openrouter/<model>" (e.g. openrouter/qwen/qwen3-next-80b-a3b-instruct) is served
    # by OpenRouter, where thinking levels do not apply. table_sql covers single-table answers
    # and table steps; plan_synthesis is the multistep final answer.
    table_sql_model: str = Field("", validation_alias="TABLE_SQL_MODEL")
    planner_model: str = Field("", validation_alias="PLANNER_MODEL")
    plan_synthesis_model: str = Field("", validation_alias="PLAN_SYNTHESIS_MODEL")
    # Gemini thinking level for the plan call, and for the value-extraction and final-answer
    # calls. Measured 2026-12-04: low cut the plan call from about 4.6 s to 1.5 s with the same
    # plans; minimal cut the final answer from about 1.3 s to 0.6 s.
    plan_thinking_level: ThinkingLevel = Field("low", validation_alias="PLAN_THINKING_LEVEL")
    plan_synthesis_thinking_level: ThinkingLevel = Field(
        "minimal", validation_alias="PLAN_SYNTHESIS_THINKING_LEVEL"
    )
    # Model that rewrites a follow-up into a question that stands on its own, before routing.
    # Empty means GEMINI_SUMMARY_MODEL. Called only when the turn has earlier messages.
    rewrite_model: str = Field("", validation_alias="REWRITE_MODEL")
    # Gemini thinking level per call. Measured 2026-12-04 on one answer prompt: flash with the
    # default thinking took 1.85 s to its first token, with minimal 0.76 s. SQL stays at low,
    # because a wrong query costs a retry.
    answer_thinking_level: ThinkingLevel = Field(
        "minimal", validation_alias="ANSWER_THINKING_LEVEL"
    )
    table_sql_thinking_level: ThinkingLevel = Field(
        "low", validation_alias="TABLE_SQL_THINKING_LEVEL"
    )
    summary_thinking_level: ThinkingLevel = Field(
        "minimal", validation_alias="SUMMARY_THINKING_LEVEL"
    )
    rewrite_thinking_level: ThinkingLevel = Field(
        "minimal", validation_alias="REWRITE_THINKING_LEVEL"
    )

    @property
    def is_cloud(self) -> bool:
        """True when the app runs in a cloud environment: any APP_MODE other than local."""
        return self.app_mode != "local"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings loaded from the environment."""
    return Settings()
