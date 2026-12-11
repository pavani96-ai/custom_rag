"""Application settings. The only module that reads environment variables.

Each field names its environment variable in validation_alias, so the .env keys stay the same
as before. Attribute names stay lowercase; populate_by_name lets code and tests pass them too.
"""

from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, HttpUrl, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

ThinkingLevel = Literal["minimal", "low", "medium", "high"]
# An arXiv category such as cs.CL, math.AG, or hep-th. It goes into the arXiv search query, so
# anything else is refused at startup.
ArxivCategory = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z-]*(\.[A-Za-z-]+)?$")]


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
    # stderr for the command-line tools, which keep stdout for their JSON result.
    log_stream: Literal["stdout", "stderr"] = Field("stdout", validation_alias="LOG_STREAM")
    redis_url: str = Field("redis://localhost:6379/0", validation_alias="REDIS_URL")
    database_url: str = Field("", validation_alias="DATABASE_URL")
    # Read-only role used to run dataset queries. Migration 0007 creates rag_readonly (NOLOGIN).
    readonly_database_url: str = Field("", validation_alias="READONLY_DATABASE_URL")
    # Neo4j holds the chunks (text, vectors, keyword index) and the knowledge graph (entities and
    # which chunks mention them); tables stay in PostgreSQL (owner, 2026-12-09).
    neo4j_uri: str = Field("bolt://localhost:7687", validation_alias="NEO4J_URI")
    neo4j_user: str = Field("neo4j", validation_alias="NEO4J_USER")
    neo4j_password: SecretStr = Field(SecretStr(""), validation_alias="NEO4J_PASSWORD")
    # Seconds one Neo4j query may take: API requests, and the worker's bulk writes.
    neo4j_timeout_s: float = Field(30.0, gt=0, validation_alias="NEO4J_TIMEOUT_S")
    neo4j_worker_timeout_s: float = Field(60.0, gt=0, validation_alias="NEO4J_WORKER_TIMEOUT_S")
    # Neo4j filters a vector or keyword search after taking its top candidates, so a scoped
    # search asks for CHUNK_SEARCH_OVERSAMPLE times the chunks it needs, and doubles the request
    # until enough pass the scope or CHUNK_SEARCH_MAX_CANDIDATES is reached.
    chunk_search_oversample: int = Field(
        4, ge=1, le=100, validation_alias="CHUNK_SEARCH_OVERSAMPLE"
    )
    chunk_search_max_candidates: int = Field(
        2000, ge=1, le=100_000, validation_alias="CHUNK_SEARCH_MAX_CANDIDATES"
    )
    # Chunks per write request when a document is indexed.
    chunk_write_batch: int = Field(200, ge=1, le=5000, validation_alias="CHUNK_WRITE_BATCH")
    # Build each new document's graph after indexing (about one small-model call per chunk).
    # Off by default; `make graph` builds it for documents already indexed.
    graph_enabled: bool = Field(False, validation_alias="GRAPH_ENABLED")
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
    # Where Google publishes the certificates that sign ID tokens, how long one fetch may take,
    # and how long the certificates are kept before they are fetched again.
    google_certs_url: str = Field(
        "https://www.googleapis.com/oauth2/v1/certs", validation_alias="GOOGLE_CERTS_URL"
    )
    google_certs_timeout_s: float = Field(5.0, gt=0, validation_alias="GOOGLE_CERTS_TIMEOUT_S")
    google_certs_cache_s: float = Field(3600.0, gt=0, validation_alias="GOOGLE_CERTS_CACHE_S")

    # ---------------------------------------------------------------------------------------
    # MCP server (app/mcp): serves the RAG tools over streamable HTTP to other agents
    # (QueryMesh) and calls this API with the client in app/mcp/client.py (owner, 2026-12-08)
    # ---------------------------------------------------------------------------------------
    # "streamable-http" for agents on the network; "stdio" for a local Claude Code or Desktop.
    mcp_transport: Literal["streamable-http", "stdio"] = Field(
        "streamable-http", validation_alias="MCP_TRANSPORT"
    )
    # Address the HTTP server listens on; tools are at http://<host>:<port>/mcp. Compose sets
    # 0.0.0.0 inside the container and publishes the port on 127.0.0.1 only.
    mcp_host: str = Field("127.0.0.1", validation_alias="MCP_HOST")
    mcp_port: int = Field(8765, ge=1, le=65535, validation_alias="MCP_PORT")
    # Comma-separated Host header values the HTTP server accepts (DNS rebinding protection).
    # "mcp:8765" is the Compose service name other containers use on the rag-mcp network.
    mcp_allowed_hosts: str = Field(
        "127.0.0.1:8765,localhost:8765,mcp:8765", validation_alias="MCP_ALLOWED_HOSTS"
    )
    mcp_api_url: str = Field("http://127.0.0.1:8000", validation_alias="MCP_API_URL")
    # Google ID token sent as a bearer token. Empty: requests act as the local dev user.
    mcp_api_token: SecretStr = Field(SecretStr(""), validation_alias="MCP_API_TOKEN")
    # Workspace whose collections list_collections returns (default: the dev fixture, 0002).
    mcp_workspace_id: UUID = Field(
        UUID("00000000-0000-4000-8000-000000000002"), validation_alias="MCP_WORKSPACE_ID"
    )
    # Folder ingest_file may read from. Empty disables ingest_file, so the model cannot upload
    # arbitrary local files such as .env or SSH keys.
    mcp_upload_dir: str = Field("", validation_alias="MCP_UPLOAD_DIR")
    # /ask can run several model calls (multistep), so the HTTP timeout is generous.
    mcp_timeout_seconds: float = Field(300.0, gt=0, validation_alias="MCP_TIMEOUT_SECONDS")

    # ---------------------------------------------------------------------------------------
    # Storage: local folder for originals, and Google Cloud project settings
    # ---------------------------------------------------------------------------------------
    local_storage_path: str = Field("data/storage", validation_alias="LOCAL_STORAGE_PATH")
    google_cloud_project: str = Field("", validation_alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field("global", validation_alias="GOOGLE_CLOUD_LOCATION")
    # Document AI OCR reads PDFs and images that the layout reader finds no text in.
    # An empty processor ID turns it off.
    document_ai_location: str = Field("us", validation_alias="DOCUMENT_AI_LOCATION")
    document_ai_processor_id: str = Field("", validation_alias="DOCUMENT_AI_PROCESSOR_ID")
    # OCR is off until it is fully built (owner, 2026-12-11): a PDF or image with no text layer
    # fails with a clear message. Turn on with OCR_ENABLED=true (and a processor ID).
    ocr_enabled: bool = Field(False, validation_alias="OCR_ENABLED")
    # A PDF whose share of pages with no readable text is above this is refused as scanned
    # (owner, 2026-12-11: scanned pages are not supported yet, and a mixed PDF must not be indexed
    # from its text pages alone). Blank or figure-only pages stay under it.
    scanned_pages_max_share: float = Field(
        0.2, ge=0, le=1, validation_alias="SCANNED_PAGES_MAX_SHARE"
    )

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
    # Upload by web link (owner, 2026-12-09): the whole download, redirects included, must finish
    # within this time, and at most this many redirects are followed (each one is checked again).
    url_fetch_timeout_s: float = Field(30.0, gt=0, validation_alias="URL_FETCH_TIMEOUT_S")
    url_fetch_max_redirects: int = Field(3, ge=0, le=10, validation_alias="URL_FETCH_MAX_REDIRECTS")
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
    # Ingest chunking: sizes in characters, and the embedding batch size per Vertex request
    # ---------------------------------------------------------------------------------------
    chunk_chars: int = Field(800, validation_alias="CHUNK_CHARS")
    chunk_overlap_chars: int = Field(100, validation_alias="CHUNK_OVERLAP_CHARS")
    embed_batch_size: int = Field(32, validation_alias="EMBED_BATCH_SIZE")
    # Table files: most distinct values of one varied text column (tickers, names) on its card
    table_card_max_values: int = Field(
        10000, ge=0, le=100000, validation_alias="TABLE_CARD_MAX_VALUES"
    )
    # Layout reader: llmsherpa's self-hosted nlm-ingestor (owner, 2026-12-09).
    # The worker posts a PDF, DOCX, PPTX, or HTML file to the ingestor and chunks the layout
    # blocks it returns: neighboring blocks under one heading are joined up to this many characters
    # (about 512 tokens); a table is a chunk of its own.
    layout_ingestor_url: str = Field("http://ingestor:5001", validation_alias="LAYOUT_INGESTOR_URL")
    layout_ingestor_timeout_s: float = Field(
        300.0, gt=0, validation_alias="LAYOUT_INGESTOR_TIMEOUT_S"
    )
    layout_ingestor_attempts: int = Field(
        3, ge=1, le=6, validation_alias="LAYOUT_INGESTOR_ATTEMPTS"
    )
    layout_ingestor_backoff_s: float = Field(
        2.0, gt=0, le=30, validation_alias="LAYOUT_INGESTOR_BACKOFF_S"
    )
    layout_chunk_chars: int = Field(2000, ge=200, validation_alias="LAYOUT_CHUNK_CHARS")

    # ---------------------------------------------------------------------------------------
    # Vertex AI embeddings and ranking (owner, 2026-12-09: replace Jina; same credentials as Gemini)
    # ---------------------------------------------------------------------------------------
    embedding_model: str = Field("gemini-embedding-001", validation_alias="EMBEDDING_MODEL")
    # Embedding models are served from a region, not from "global".
    embedding_location: str = Field("us-central1", validation_alias="EMBEDDING_LOCATION")
    # Vector size of the chunk index. Changing it needs a new index name and a re-embed.
    embedding_dimension: int = Field(512, validation_alias="EMBEDDING_DIMENSION")
    # Other embedding models a collection may be moved to (owner, 2026-12-11), as model:dimension.
    # Moving rebuilds that collection's vectors in the background; the old ones serve until then.
    embedding_profile_options: list[str] = Field(
        ["gemini-embedding-001:768", "gemini-embedding-001:1536", "gemini-embedding-001:3072"],
        validation_alias="EMBEDDING_PROFILE_OPTIONS",
    )
    # A rebuild that has made no progress for this long (the worker was killed) counts as failed
    # and can be started again, resuming where it stopped.
    embedding_migration_stale_s: int = Field(
        900, ge=60, validation_alias="EMBEDDING_MIGRATION_STALE_S"
    )
    # One embedding request: its timeout, and the attempts and base wait (seconds, doubled each
    # time, with jitter) for a rate limit (429), server error, or timeout.
    embedding_timeout_ms: int = Field(30000, gt=0, validation_alias="EMBEDDING_TIMEOUT_MS")
    embedding_retry_attempts: int = Field(
        4, ge=1, le=8, validation_alias="EMBEDDING_RETRY_ATTEMPTS"
    )
    embedding_retry_base_s: float = Field(2.0, ge=0, validation_alias="EMBEDDING_RETRY_BASE_S")
    # Vertex AI ranking API (Discovery Engine), called in the global location.
    rerank_model: str = Field("semantic-ranker-default@latest", validation_alias="RERANK_MODEL")
    # Rerank calls hit by a rate limit (HTTP 429), a timeout, or a dropped connection are retried
    # this many times in all, waiting about base, 2x base, 4x base seconds (with jitter) between.
    rerank_retry_attempts: int = Field(4, ge=1, le=8, validation_alias="RERANK_RETRY_ATTEMPTS")
    rerank_retry_base_s: float = Field(5.0, ge=0, validation_alias="RERANK_RETRY_BASE_S")
    # Timeout of one rerank request.
    rerank_timeout_s: float = Field(30.0, gt=0, validation_alias="RERANK_TIMEOUT_S")
    # Gemini bills input tokens served from its prompt cache at this share of the input price
    # (0.1 for Gemini 2.5 and later). Used only to price calls in the usage log.
    gemini_cached_input_price_factor: float = Field(
        0.1, ge=0, le=1, validation_alias="GEMINI_CACHED_INPUT_PRICE_FACTOR"
    )
    # How many fused candidates go to the reranker, how many reranked passages the answer model
    # may see, the lowest rerank score kept (0 keeps all), and a hard cap on their total text.
    rerank_candidates: int = Field(40, ge=1, le=100, validation_alias="RERANK_CANDIDATES")
    answer_top_k: int = Field(20, ge=1, le=50, validation_alias="ANSWER_TOP_K")
    rerank_min_score: float = Field(0.0, ge=0, le=1, validation_alias="RERANK_MIN_SCORE")
    answer_context_max_chars: int = Field(
        24000, ge=1000, validation_alias="ANSWER_CONTEXT_MAX_CHARS"
    )
    # Neighbor chunks: for the NEIGHBOR_TOP_N best reranked passages, also send the NEIGHBOR_CHUNKS
    # chunks before and after each (0 turns it off). A passage keeps its neighbors ahead of
    # lower-ranked passages within the text cap. Multihop questions use NEIGHBOR_CHUNKS_MULTIHOP.
    neighbor_chunks: int = Field(1, ge=0, le=3, validation_alias="NEIGHBOR_CHUNKS")
    neighbor_chunks_multihop: int = Field(
        1, ge=0, le=3, validation_alias="NEIGHBOR_CHUNKS_MULTIHOP"
    )
    neighbor_top_n: int = Field(10, ge=1, le=20, validation_alias="NEIGHBOR_TOP_N")
    # A passage this long or longer gets no neighbors: a long (layout) chunk holds its context.
    neighbor_max_passage_chars: int = Field(
        1000, ge=0, validation_alias="NEIGHBOR_MAX_PASSAGE_CHARS"
    )

    # ---------------------------------------------------------------------------------------
    # Gemini: API key and models for answers and the offline eval judge
    # ---------------------------------------------------------------------------------------
    gemini_api_key: SecretStr = Field(SecretStr(""), validation_alias="GEMINI_API_KEY")
    # Call Gemini through Vertex AI in GOOGLE_CLOUD_PROJECT even when GEMINI_API_KEY is set.
    # Credentials come from GOOGLE_APPLICATION_CREDENTIALS (or Workload Identity in GKE).
    gemini_vertex: bool = Field(False, validation_alias="GEMINI_VERTEX")
    # true: the offline eval judge calls Google AI Studio with GEMINI_API_KEY, so its quota is
    # separate from the app's Vertex calls. false: the judge follows the app's rule.
    judge_ai_studio: bool = Field(False, validation_alias="JUDGE_AI_STUDIO")
    # RAG query engine: the model that writes answers in /collections/{id}/ask.
    gemini_model: str = Field("gemini-3.5-flash", validation_alias="GEMINI_MODEL")
    # Small, cheap model for conversation summaries. Summaries never need the answer model.
    gemini_summary_model: str = Field(
        "gemini-3.5-flash-lite", validation_alias="GEMINI_SUMMARY_MODEL"
    )
    # Document titles at ingest (LlamaIndex TitleExtractor, small model): chunks read from the
    # start of each text document. Titles feed the router's document choice and the answer.
    title_extract_nodes: int = Field(5, ge=1, le=20, validation_alias="TITLE_EXTRACT_NODES")
    # Offline eval judge: writes eval questions and grades answers. Differs from gemini_model.
    gemini_judge_model: str = Field("gemini-4-hydrogen", validation_alias="GEMINI_JUDGE_MODEL")
    # Set: the offline eval judge is this OpenAI model (OPENAI_API_KEY), a different model family
    # from the app's Gemini answers. Empty: the Gemini judge above. The app never calls OpenAI.
    judge_openai_model: str = Field("", validation_alias="JUDGE_OPENAI_MODEL")
    openai_api_key: SecretStr = Field(SecretStr(""), validation_alias="OPENAI_API_KEY")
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
    # A Gemini call (answers, summaries, planner, table SQL, rewrites) hit by a rate limit, a
    # server error, a Vertex 504 deadline, or a dropped connection is tried this many times in all
    # (the SDK retries it), waiting base, 2x base, ... seconds up to the cap, with jitter.
    generation_retry_attempts: int = Field(
        3, ge=1, le=6, validation_alias="GENERATION_RETRY_ATTEMPTS"
    )
    generation_retry_base_s: float = Field(
        1.0, gt=0, le=30, validation_alias="GENERATION_RETRY_BASE_S"
    )
    generation_retry_max_s: float = Field(
        8.0, gt=0, le=60, validation_alias="GENERATION_RETRY_MAX_S"
    )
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
    # Retrieval: weights for merging the vector, BM25 and graph result lists by rank (weighted
    # reciprocal rank fusion: weight / (RETRIEVAL_RRF_K + rank))
    # ---------------------------------------------------------------------------------------
    # 60 is the usual RRF constant; a smaller value gives a branch's top ranks more pull.
    retrieval_rrf_k: int = Field(60, ge=1, validation_alias="RETRIEVAL_RRF_K")
    # Vector 0.5 / keyword 0.5 (owner, 2026-12-09, Vertex embeddings and rerank): on 61 questions
    # with 102 gold quotes, quotes in the answer context were 93 at 0.5/0.5 against 89 at 0.3/0.7
    # and 88 at 0.7/0.3; on vague, typo-ridden rewrites of the same questions 85 against 81 and
    # 83 (0.6/0.4: 86). Worse above 0.7 and for vector only. The 2026-12-08 check with Jina
    # vectors favored 0.3/0.7.
    retrieval_vector_weight: float = Field(0.5, validation_alias="RETRIEVAL_VECTOR_WEIGHT")
    retrieval_keyword_weight: float = Field(0.5, validation_alias="RETRIEVAL_KEYWORD_WEIGHT")
    # Third branch: chunks found through the knowledge graph. Weight 0 turns the branch off
    # (no graph call at all). The multihop weight applies to questions the router marks multihop.
    retrieval_graph_weight: float = Field(0.0, ge=0, validation_alias="RETRIEVAL_GRAPH_WEIGHT")
    retrieval_graph_multihop_weight: float = Field(
        0.0, ge=0, validation_alias="RETRIEVAL_GRAPH_MULTIHOP_WEIGHT"
    )
    # Most graph chunks per question, and for a multihop question (more candidates).
    graph_top_k: int = Field(20, ge=1, validation_alias="GRAPH_TOP_K")
    graph_multihop_top_k: int = Field(40, ge=1, validation_alias="GRAPH_MULTIHOP_TOP_K")
    # Question entities matched in the graph, and entity paths the extractor writes per chunk.
    graph_seed_entities: int = Field(5, ge=1, validation_alias="GRAPH_SEED_ENTITIES")
    graph_max_paths_per_chunk: int = Field(10, ge=1, validation_alias="GRAPH_MAX_PATHS_PER_CHUNK")
    # Model that reads each chunk for entities. Empty means GEMINI_SUMMARY_MODEL (small, cheap).
    graph_extract_model: str = Field("", validation_alias="GRAPH_EXTRACT_MODEL")
    # An off_topic choice at or above this router confidence is refused at once, with no search
    # (owner, 2026-12-08). Below it the question goes to document search, whose answer prompt
    # still refuses an off-topic question (OFF_TOPIC_RULE). 0.9: in a replay of the 155 v4
    # questions the router judged about 40 questions on novel characters off_topic at up to 0.85,
    # and the real off-topic ones at 0.90 to 1.00.
    router_off_topic_min_confidence: float = Field(
        0.9, ge=0, le=1, validation_alias="ROUTER_OFF_TOPIC_MIN_CONFIDENCE"
    )
    # A busy router (429, 5xx, timeout, lost connection) is retried with doubling backoff, and a
    # Retry-After header is honored. When it is still down the question fails with 503; it is
    # never sent to document search instead (owner, 2026-12-08). 4 retries from 1 s, capped at
    # 8 s, wait at most about 15 s.
    router_max_retries: int = Field(4, ge=0, le=8, validation_alias="ROUTER_MAX_RETRIES")
    router_backoff_initial_s: float = Field(
        1.0, gt=0, le=30, validation_alias="ROUTER_BACKOFF_INITIAL_S"
    )
    router_backoff_max_s: float = Field(8.0, gt=0, le=60, validation_alias="ROUTER_BACKOFF_MAX_S")
    # Celery ingest tasks: retries after a transient failure, and the first backoff in seconds.
    worker_task_retries: int = Field(2, ge=0, le=10, validation_alias="WORKER_TASK_RETRIES")
    worker_retry_backoff_s: int = Field(30, ge=1, validation_alias="WORKER_RETRY_BACKOFF_S")
    # Seconds one graph build may run before the worker stops it and logs the failure.
    graph_build_timeout_s: int = Field(1200, validation_alias="GRAPH_BUILD_TIMEOUT_S")
    # Per-call timeout for a summary answer; a long summary (thousands of tokens) outlasts the
    # 30 s generation default and fails with a Vertex 504.
    summary_answer_timeout_ms: int = Field(
        120_000, ge=1000, validation_alias="SUMMARY_ANSWER_TIMEOUT_MS"
    )
    # Model for summary answers; empty means GEMINI_MODEL.
    summary_answer_model: str = Field("", validation_alias="SUMMARY_ANSWER_MODEL")
    # Extra attempts when model-written table code fails: the error goes back to the model.
    table_query_retries: int = Field(2, ge=0, le=3, validation_alias="TABLE_QUERY_RETRIES")
    # Sample rows per table shown to the model that writes table SQL.
    table_sample_rows: int = Field(3, ge=0, le=20, validation_alias="TABLE_SAMPLE_ROWS")
    # Most result rows kept from one table query, for the answer and for later steps.
    table_max_result_rows: int = Field(
        50, ge=1, le=1000, validation_alias="TABLE_MAX_RESULT_ROWS"
    )
    # Time limit for one model-written SQL query on PostgreSQL.
    table_sql_timeout_ms: int = Field(
        15_000, ge=1000, le=120_000, validation_alias="TABLE_SQL_TIMEOUT_MS"
    )
    # Memory per sort or hash step for model-written SQL, so one query cannot take the
    # server's RAM (PostgreSQL work_mem syntax, e.g. 64MB).
    table_sql_work_mem: str = Field(
        "64MB", pattern=r"^[0-9]+(kB|MB|GB)$", validation_alias="TABLE_SQL_WORK_MEM"
    )
    # Question rewrite: earlier messages it reads, characters kept per message, and the
    # longest usable rewrite (in characters, and as a multiple of the question's length).
    rewrite_history_messages: int = Field(
        6, ge=0, le=40, validation_alias="REWRITE_HISTORY_MESSAGES"
    )
    rewrite_message_chars: int = Field(
        1500, ge=100, le=20_000, validation_alias="REWRITE_MESSAGE_CHARS"
    )
    rewrite_max_chars: int = Field(2000, ge=100, le=20_000, validation_alias="REWRITE_MAX_CHARS")
    rewrite_max_growth: int = Field(6, ge=1, le=50, validation_alias="REWRITE_MAX_GROWTH")
    # Characters of columns per table shown in the rewrite's catalog of the collection.
    catalog_column_chars: int = Field(300, ge=50, le=5000, validation_alias="CATALOG_COLUMN_CHARS")
    # Most file names a no-evidence reply lists when it names what the collection holds.
    no_evidence_documents: int = Field(
        30, ge=1, le=200, validation_alias="NO_EVIDENCE_DOCUMENTS"
    )
    # Most sub-questions the plan-and-execute pipeline runs for one question.
    plan_max_steps: int = Field(4, ge=1, le=6, validation_alias="PLAN_MAX_STEPS")
    # Most independent plan steps that run at the same time.
    plan_max_parallel_steps: int = Field(4, ge=1, le=8, validation_alias="PLAN_MAX_PARALLEL_STEPS")
    # Model for the plan, value-extraction, and final-answer calls. Empty means GEMINI_MODEL.
    plan_model: str = Field("", validation_alias="PLAN_MODEL")
    # Gemini model per stage, overriding PLAN_MODEL; empty means PLAN_MODEL. table_sql covers
    # single-table answers and table steps; plan_synthesis is the multistep final answer.
    table_sql_model: str = Field("", validation_alias="TABLE_SQL_MODEL")
    planner_model: str = Field("", validation_alias="PLANNER_MODEL")
    plan_synthesis_model: str = Field("", validation_alias="PLAN_SYNTHESIS_MODEL")
    # Per-call model timeouts (ms) for the planner (and value extraction), table SQL, and the
    # multistep final answer. Their prompts are long, and at the 30 s GENERATION_TIMEOUT_MS
    # default Vertex answered 504 twice and the 60 s retry budget ran out (M10, 2026-12-07).
    plan_timeout_ms: int = Field(60_000, ge=1000, validation_alias="PLAN_TIMEOUT_MS")
    table_sql_model_timeout_ms: int = Field(
        60_000, ge=1000, validation_alias="TABLE_SQL_MODEL_TIMEOUT_MS"
    )
    synthesis_timeout_ms: int = Field(60_000, ge=1000, validation_alias="SYNTHESIS_TIMEOUT_MS")
    # Gemini thinking level for the plan call, and for the value-extraction and final-answer
    # calls. Measured 2026-12-04: low cut the plan call from about 4.6 s to 1.5 s with the same
    # plans; minimal cut the final answer from about 1.3 s to 0.6 s.
    plan_thinking_level: ThinkingLevel = Field("low", validation_alias="PLAN_THINKING_LEVEL")
    plan_synthesis_thinking_level: ThinkingLevel = Field(
        "low", validation_alias="PLAN_SYNTHESIS_THINKING_LEVEL"
    )
    # Multihop questions (router multihop "yes"): after the first search a small model checks
    # that the passages show every fact the question needs; a missing fact becomes a short search
    # question (at most SUFFICIENCY_MAX_MISSING), searched for QUESTION_PART_CANDIDATES
    # candidates and reranked on its own, and the rankings are taken in turn (owner, 2026-12-11;
    # replaces the question split). 2026-12-08: seven novel misses ranked 44 to past 200 for the
    # whole question (under any vector/keyword weights) and 1 to 7 for the part on its own.
    # Off means a multihop question is searched once. SUFFICIENCY_MODEL empty means
    # GEMINI_SUMMARY_MODEL; each passage is shown to the check up to SUFFICIENCY_PASSAGE_CHARS.
    sufficiency_check: bool = Field(True, validation_alias="SUFFICIENCY_CHECK")
    sufficiency_max_missing: int = Field(
        3, ge=1, le=6, validation_alias="SUFFICIENCY_MAX_MISSING"
    )
    sufficiency_passage_chars: int = Field(
        700, ge=100, le=4000, validation_alias="SUFFICIENCY_PASSAGE_CHARS"
    )
    sufficiency_model: str = Field("", validation_alias="SUFFICIENCY_MODEL")
    question_part_candidates: int = Field(
        20, ge=1, le=100, validation_alias="QUESTION_PART_CANDIDATES"
    )
    # Model that rewrites a follow-up into a question that stands on its own, before routing.
    # Empty means GEMINI_SUMMARY_MODEL. Called only when the turn has earlier messages.
    rewrite_model: str = Field("", validation_alias="REWRITE_MODEL")
    # Gemini thinking level per call: low everywhere (owner's decision, 2026-12-06). Measured
    # 2026-12-04 on one answer prompt: flash with the default thinking took 1.85 s to its first
    # token, with minimal 0.76 s.
    answer_thinking_level: ThinkingLevel = Field("low", validation_alias="ANSWER_THINKING_LEVEL")
    table_sql_thinking_level: ThinkingLevel = Field(
        "low", validation_alias="TABLE_SQL_THINKING_LEVEL"
    )
    summary_thinking_level: ThinkingLevel = Field("low", validation_alias="SUMMARY_THINKING_LEVEL")
    rewrite_thinking_level: ThinkingLevel = Field("low", validation_alias="REWRITE_THINKING_LEVEL")
    # Guard rails (app/guardrails/): a TypeSafe yes/no rail on each answer (timeout
    # GUARDRAILS_TIMEOUT_S, no retries, fails open) and a NeMo scan of each chunk at ingest
    # (questions are checked for injection by the router). Empty GUARDRAILS_MODEL means
    # GEMINI_SUMMARY_MODEL; it serves the chunk rail only.
    # GUARDRAILS_DOC_SCAN: "flagged" sends only chunks that match an instruction-like pattern
    # to the model rail, "all" sends every chunk. GUARDRAILS_DOC_ACTION: "wrap" keeps a risky
    # chunk but marks it as untrusted for the answer model, "exclude" drops it from answers.
    guardrails_enabled: bool = Field(True, validation_alias="GUARDRAILS_ENABLED")
    # Chunks scanned at the same time at ingest, and rail verdicts kept in memory.
    guardrails_doc_concurrency: int = Field(
        8, ge=1, le=64, validation_alias="GUARDRAILS_DOC_CONCURRENCY"
    )
    guardrails_cache_size: int = Field(4000, ge=0, validation_alias="GUARDRAILS_CACHE_SIZE")
    guardrails_model: str = Field("", validation_alias="GUARDRAILS_MODEL")
    guardrails_timeout_s: float = Field(10.0, gt=0, le=60, validation_alias="GUARDRAILS_TIMEOUT_S")
    guardrails_doc_scan: Literal["flagged", "all"] = Field(
        "flagged", validation_alias="GUARDRAILS_DOC_SCAN"
    )
    guardrails_doc_action: Literal["wrap", "exclude"] = Field(
        "wrap", validation_alias="GUARDRAILS_DOC_ACTION"
    )

    # ---------------------------------------------------------------------------------------
    # Agents (QueryMesh): reach this API only over HTTP, through src/agents/retrieval
    # ---------------------------------------------------------------------------------------
    # This API as the agents see it. Locally the agents run next to the API in Compose.
    rag_base_url: HttpUrl = Field(
        HttpUrl("http://api:8000"), validation_alias="RAG_BASE_URL"
    )
    # Collection a question searches when the caller names none.
    rag_collection_id: UUID | None = Field(None, validation_alias="RAG_COLLECTION_ID")
    rag_connect_timeout_seconds: float = Field(
        5.0, gt=0, validation_alias="RAG_CONNECT_TIMEOUT_SECONDS"
    )
    # /ask runs the answer model, so reads get a generous limit.
    rag_read_timeout_seconds: float = Field(60.0, gt=0, validation_alias="RAG_READ_TIMEOUT_SECONDS")
    # Attempts per call, including the first. Only 429/503, connect errors, and timeouts of
    # read-only calls are retried.
    rag_max_attempts: int = Field(3, ge=1, le=6, validation_alias="RAG_MAX_ATTEMPTS")
    rag_backoff_initial_seconds: float = Field(
        0.5, gt=0, validation_alias="RAG_BACKOFF_INITIAL_SECONDS"
    )
    rag_backoff_max_seconds: float = Field(8.0, gt=0, validation_alias="RAG_BACKOFF_MAX_SECONDS")
    # 20 like ANSWER_TOP_K (2026-12-10): at 8 the chunk holding the numbers of a comparison
    # question was at rank 15 of the same search and never reached the grader.
    rag_search_top_k: int = Field(20, ge=1, le=40, validation_alias="RAG_SEARCH_TOP_K")
    # Cloud only: the API verifies Google ID tokens against its OAuth client ID, so that ID is
    # the audience. The service account is the one the agents impersonate.
    rag_id_token_audience: str = Field("", validation_alias="RAG_ID_TOKEN_AUDIENCE")
    rag_service_account: str = Field("", validation_alias="RAG_SERVICE_ACCOUNT")
    # The gateway refuses a request with no bearer token when this is true or in cloud mode.
    # Off locally so the web app works without sign-in (the API then acts as the dev user).
    gateway_require_sign_in: bool = Field(False, validation_alias="GATEWAY_REQUIRE_SIGN_IN")

    arxiv_api_url: HttpUrl = Field(
        HttpUrl("https://export.arxiv.org/api/query"), validation_alias="ARXIV_API_URL"
    )
    # PDFs are fetched from here by versioned ID, never from links inside the feed.
    arxiv_pdf_base_url: HttpUrl = Field(
        HttpUrl("https://arxiv.org/pdf/"), validation_alias="ARXIV_PDF_BASE_URL"
    )
    # Categories the daily run fetches, e.g. ["cs.CL", "cs.IR"] (JSON list in the env var).
    arxiv_categories: list[ArxivCategory] = Field(
        default_factory=lambda: ["cs.CL"], min_length=1, validation_alias="ARXIV_CATEGORIES"
    )
    # arXiv's terms allow one request every 3 seconds. Applies to the API and PDF downloads.
    arxiv_min_interval_seconds: float = Field(
        3.0, ge=3.0, validation_alias="ARXIV_MIN_INTERVAL_SECONDS"
    )
    arxiv_connect_timeout_seconds: float = Field(
        10.0, gt=0, validation_alias="ARXIV_CONNECT_TIMEOUT_SECONDS"
    )
    arxiv_read_timeout_seconds: float = Field(
        60.0, gt=0, validation_alias="ARXIV_READ_TIMEOUT_SECONDS"
    )
    arxiv_max_attempts: int = Field(4, ge=1, le=6, validation_alias="ARXIV_MAX_ATTEMPTS")
    arxiv_backoff_initial_seconds: float = Field(
        3.0, gt=0, validation_alias="ARXIV_BACKOFF_INITIAL_SECONDS"
    )
    arxiv_backoff_max_seconds: float = Field(
        60.0, gt=0, validation_alias="ARXIV_BACKOFF_MAX_SECONDS"
    )
    # Entries per API page (arXiv allows up to 2000; smaller pages fail less).
    arxiv_page_size: int = Field(100, ge=1, le=2000, validation_alias="ARXIV_PAGE_SIZE")
    # How far back a run looks for new or updated papers.
    arxiv_lookback_days: int = Field(90, ge=1, validation_alias="ARXIV_LOOKBACK_DAYS")
    # Papers ingested per run, across all categories.
    max_papers_per_run: int = Field(50, ge=1, validation_alias="MAX_PAPERS_PER_RUN")
    # Larger PDFs are skipped and recorded as failed.
    arxiv_pdf_max_bytes: int = Field(
        50 * 1024 * 1024, ge=1024, validation_alias="ARXIV_PDF_MAX_BYTES"
    )

    # Per-question caps, enforced by the agents' shared middleware.
    agent_max_steps: int = Field(14, ge=1, validation_alias="AGENT_MAX_STEPS")
    # Stop questions that carry an order for the assistant (prompt injection) before any model call.
    agent_injection_screen: bool = Field(True, validation_alias="AGENT_INJECTION_SCREEN")
    # Mask emails, phone and card numbers, SSNs, IPs, and pasted keys in a question (RAG routes
    # and the QueryMesh gateway) before any model, search, cache, history, or Langfuse sees it.
    mask_pii: bool = Field(True, validation_alias="MASK_PII")
    # When a Gemini call fails for a passing reason (429, 5xx, timeout) after the SDK's retries,
    # try the other model once: the answer model and the small model back each other up. The
    # RAG's eval judge never falls back, so its grades stay comparable.
    model_fallback: bool = Field(True, validation_alias="MODEL_FALLBACK")
    agent_max_tool_calls: int = Field(20, ge=1, validation_alias="AGENT_MAX_TOOL_CALLS")
    agent_max_cost_usd: float = Field(0.50, gt=0, validation_alias="AGENT_MAX_COST_USD")
    # The gateway's exact-match answer cache in Redis (milestone 5): seconds an answer is kept
    # (0 turns it off; at most a day, which is also how long cited passage text stays in Redis),
    # seconds to wait for Redis before answering uncached, and the key prefix.
    agent_cache_ttl_seconds: int = Field(
        3600, ge=0, le=86400, validation_alias="AGENT_CACHE_TTL_SECONDS"
    )
    agent_cache_timeout_seconds: float = Field(
        1.0, gt=0, validation_alias="AGENT_CACHE_TIMEOUT_SECONDS"
    )
    agent_cache_prefix: str = Field(
        "qm:answer:", min_length=1, validation_alias="AGENT_CACHE_PREFIX"
    )
    # Passages quoted in an agent answer, and characters of each.
    agent_answer_max_passages: int = Field(
        3, ge=1, le=10, validation_alias="AGENT_ANSWER_MAX_PASSAGES"
    )
    agent_answer_snippet_chars: int = Field(
        400, ge=50, validation_alias="AGENT_ANSWER_SNIPPET_CHARS"
    )
    # Graded research loop (milestone 3): rewrites after a grade that says "not enough", the
    # models of its three calls (empty: the small model for grader and rewrite, the answer model
    # for the answer), their output cap, how much of a passage the grader reads, the longest
    # rewritten query, and LangGraph's step backstop behind the caps above.
    agent_max_rewrites: int = Field(2, ge=0, le=5, validation_alias="AGENT_MAX_REWRITES")
    agent_grader_model: str = Field("", validation_alias="AGENT_GRADER_MODEL")
    agent_answer_model: str = Field("", validation_alias="AGENT_ANSWER_MODEL")
    agent_max_output_tokens: int = Field(
        2048, ge=256, validation_alias="AGENT_MAX_OUTPUT_TOKENS"
    )
    # The grader keeps at most this many passages, best retrieval rank first (owner, 2026-12-11:
    # it kept 46 of 46 on a broad question, so grading filtered nothing and the prompt grew).
    agent_max_kept_passages: int = Field(
        12, ge=1, validation_alias="AGENT_MAX_KEPT_PASSAGES"
    )
    agent_grade_passage_chars: int = Field(
        1500, ge=200, validation_alias="AGENT_GRADE_PASSAGE_CHARS"
    )
    agent_rewrite_max_chars: int = Field(
        300, ge=50, validation_alias="AGENT_REWRITE_MAX_CHARS"
    )
    agent_recursion_limit: int = Field(40, ge=5, validation_alias="AGENT_RECURSION_LIMIT")
    # Discovery in the loop (milestone 4): searches of arXiv per question (0 turns it off), the
    # papers one question may add to the collection, and the search hits looked at to find them.
    agent_max_discoveries: int = Field(1, ge=0, le=3, validation_alias="AGENT_MAX_DISCOVERIES")
    agent_max_new_papers: int = Field(5, ge=1, le=20, validation_alias="AGENT_MAX_NEW_PAPERS")
    agent_discovery_candidates: int = Field(
        15, ge=1, le=100, validation_alias="AGENT_DISCOVERY_CANDIDATES"
    )
    # Background ingestion (2026-12-10): papers questions may queue per day (0 stops queueing),
    # seconds between runs of the ingest task, and how long a claimed paper may stay "ingesting"
    # before the next run takes it again (a crashed run).
    agent_max_queued_per_day: int = Field(
        20, ge=0, validation_alias="AGENT_MAX_QUEUED_PER_DAY"
    )
    # Most arXiv papers QueryMesh holds in one collection (in the RAG, queued, or ingesting;
    # owner, 2026-12-11): past it nothing more is queued. Papers uploaded by hand do not count.
    agent_max_papers_per_collection: int = Field(
        200, ge=1, validation_alias="AGENT_MAX_PAPERS_PER_COLLECTION"
    )
    agent_queue_poll_seconds: float = Field(
        60.0, gt=0, validation_alias="AGENT_QUEUE_POLL_SECONDS"
    )
    agent_queue_stale_seconds: float = Field(
        3600.0, gt=0, validation_alias="AGENT_QUEUE_STALE_SECONDS"
    )
    # Ingestion agent (milestone 2): seconds between checks of an ingest job, and how long one
    # paper's job may run before the agent reports it as timed out.
    agent_ingest_poll_seconds: float = Field(
        2.0, gt=0, validation_alias="AGENT_INGEST_POLL_SECONDS"
    )
    agent_ingest_timeout_seconds: float = Field(
        900.0, gt=0, validation_alias="AGENT_INGEST_TIMEOUT_SECONDS"
    )
    # Seconds to wait when the agents open their registry connection.
    agent_db_connect_timeout_seconds: int = Field(
        10, ge=1, validation_alias="AGENT_DB_CONNECT_TIMEOUT_SECONDS"
    )
    # QueryMesh conversation memory (owner, 2026-12-11), kept in the checkpointer: the last
    # AGENT_HISTORY_TURNS question-and-answer pairs word for word (each answer cut at
    # AGENT_HISTORY_ANSWER_CHARS), older ones folded by the small model into a rolling summary of
    # at most AGENT_SUMMARY_MAX_WORDS words. 0 turns turns memory off. Needs AGENT_CHECKPOINTS.
    agent_history_turns: int = Field(3, ge=0, validation_alias="AGENT_HISTORY_TURNS")
    agent_history_answer_chars: int = Field(
        600, ge=100, validation_alias="AGENT_HISTORY_ANSWER_CHARS"
    )
    agent_summary_max_words: int = Field(120, ge=20, validation_alias="AGENT_SUMMARY_MAX_WORDS")
    # Per-user request limits per minute (owner, 2026-12-11; 0 = no limit): routes that answer a
    # question (search, ask, chat) and routes that upload or index documents. Counted in Redis;
    # Redis trouble lets the request through. The prefix and the Redis timeout (seconds).
    rate_limit_questions_per_minute: int = Field(
        30, ge=0, validation_alias="RATE_LIMIT_QUESTIONS_PER_MINUTE"
    )
    rate_limit_uploads_per_minute: int = Field(
        30, ge=0, validation_alias="RATE_LIMIT_UPLOADS_PER_MINUTE"
    )
    rate_limit_prefix: str = Field("rl", validation_alias="RATE_LIMIT_PREFIX")
    rate_limit_timeout_s: float = Field(0.5, gt=0, validation_alias="RATE_LIMIT_TIMEOUT_S")

    # Collection retention (owner, 2026-12-11): a collection is kept this many days from its
    # creation, then the worker's daily task deletes it with all its data. 0 keeps them forever.
    collection_retention_days: int = Field(60, ge=0, validation_alias="COLLECTION_RETENTION_DAYS")
    # QueryMesh run-state checkpoints (owner, 2026-12-09): the gateway saves each question's graph
    # state per step in the `agents` schema (AGENT_CHECKPOINTS=false turns it off). A checkpoint
    # holds the question and passages, so a run older than AGENT_CHECKPOINT_TTL_DAYS is deleted by
    # the scheduler. The pool is the connections the saver may open.
    agent_checkpoints: bool = Field(True, validation_alias="AGENT_CHECKPOINTS")
    agent_checkpoint_ttl_days: int = Field(
        7, ge=1, validation_alias="AGENT_CHECKPOINT_TTL_DAYS"
    )
    agent_checkpoint_pool_size: int = Field(
        4, ge=1, validation_alias="AGENT_CHECKPOINT_POOL_SIZE"
    )
    # Supervisor and workers (milestone 4). AGENT_WORKERS: "local" runs the five workers inside
    # the calling process (the CLI, evals, tests); "remote" calls them as services over MCP, and
    # they call each other over A2A. AGENT_WORKER_URLS is the one registry of where each worker
    # listens (JSON; Compose overrides the hosts). The timeouts bound one MCP tool call and one
    # A2A hop; connecting gets its own short limit. AGENT_LOOKUP_ROUTE is the supervisor's
    # classification of a question (one small-model call): a lookup or a summary goes to the
    # RAG's own answer, a multihop question runs the loop with a checked search, the rest runs
    # the loop (on since 2026-12-11, owner; set it false to skip the call).
    agent_workers: Literal["local", "remote"] = Field("local", validation_alias="AGENT_WORKERS")
    agent_worker_urls: dict[str, str] = Field(
        default={
            "retrieval": "http://127.0.0.1:8201", "grader": "http://127.0.0.1:8202",
            "synthesizer": "http://127.0.0.1:8203", "discovery": "http://127.0.0.1:8204",
            "ingestion": "http://127.0.0.1:8205",
        },
        validation_alias="AGENT_WORKER_URLS",
    )
    agent_worker_timeout_seconds: float = Field(
        180.0, gt=0, validation_alias="AGENT_WORKER_TIMEOUT_SECONDS"
    )
    agent_peer_timeout_seconds: float = Field(
        120.0, gt=0, validation_alias="AGENT_PEER_TIMEOUT_SECONDS"
    )
    agent_worker_connect_timeout_seconds: float = Field(
        5.0, gt=0, validation_alias="AGENT_WORKER_CONNECT_TIMEOUT_SECONDS"
    )
    # A call that could not connect to a worker (down, restarting) is tried again: attempts in
    # all, and the doubling wait between them (first wait, longest wait). A call that reached the
    # worker and then timed out is never repeated.
    agent_worker_max_attempts: int = Field(
        3, ge=1, le=6, validation_alias="AGENT_WORKER_MAX_ATTEMPTS"
    )
    agent_worker_backoff_initial_seconds: float = Field(
        1.0, gt=0, validation_alias="AGENT_WORKER_BACKOFF_INITIAL_SECONDS"
    )
    agent_worker_backoff_max_seconds: float = Field(
        8.0, gt=0, validation_alias="AGENT_WORKER_BACKOFF_MAX_SECONDS"
    )
    agent_lookup_route: bool = Field(True, validation_alias="AGENT_LOOKUP_ROUTE")
    # Daily arXiv fetch (Celery beat in the agents scheduler): hour and minute in UTC.
    arxiv_daily_hour_utc: int = Field(3, ge=0, le=23, validation_alias="ARXIV_DAILY_HOUR_UTC")
    arxiv_daily_minute_utc: int = Field(0, ge=0, le=59, validation_alias="ARXIV_DAILY_MINUTE_UTC")

    @property
    def is_cloud(self) -> bool:
        """True when the app runs in a cloud environment: any APP_MODE other than local."""
        return self.app_mode != "local"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings loaded from the environment."""
    return Settings()
