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
    # Seconds one OpenSearch request may take: API requests, and the worker's bulk writes.
    opensearch_timeout_s: int = Field(30, ge=1, validation_alias="OPENSEARCH_TIMEOUT_S")
    opensearch_worker_timeout_s: int = Field(
        60, ge=1, validation_alias="OPENSEARCH_WORKER_TIMEOUT_S"
    )
    # Neo4j holds the knowledge graph only (entities and which chunks mention them). Chunks,
    # vectors, BM25 and tables stay in OpenSearch and PostgreSQL.
    neo4j_uri: str = Field("bolt://localhost:7687", validation_alias="NEO4J_URI")
    neo4j_user: str = Field("neo4j", validation_alias="NEO4J_USER")
    neo4j_password: SecretStr = Field(SecretStr(""), validation_alias="NEO4J_PASSWORD")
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
    # Jina rate limits (HTTP 429): attempts per batch, and seconds to wait before the next one.
    embed_rate_limit_attempts: int = Field(
        3, ge=1, le=10, validation_alias="EMBED_RATE_LIMIT_ATTEMPTS"
    )
    embed_rate_limit_wait_s: float = Field(
        62.0, ge=0, validation_alias="EMBED_RATE_LIMIT_WAIT_S"
    )
    # Table files: most distinct values of one varied text column (tickers, names) on its card
    table_card_max_values: int = Field(
        10000, ge=0, le=100000, validation_alias="TABLE_CARD_MAX_VALUES"
    )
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
    # Rerank calls hit by Jina's per-minute token limit (HTTP 429), a timeout, or a dropped
    # connection are retried this many times in all, waiting about base, 2x base, 4x base seconds
    # (with jitter) in between (2026-12-08: a 100k tokens/min key allows about 10 reranks/min).
    rerank_retry_attempts: int = Field(4, ge=1, le=8, validation_alias="RERANK_RETRY_ATTEMPTS")
    rerank_retry_base_s: float = Field(5.0, ge=0, validation_alias="RERANK_RETRY_BASE_S")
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
    # A passage this long or longer gets no neighbors: a long (Docling) chunk holds its context.
    neighbor_max_passage_chars: int = Field(
        1000, ge=0, validation_alias="NEIGHBOR_MAX_PASSAGE_CHARS"
    )
    # Spread search (questions across several documents, 2026-12-08): candidates fetched from
    # each ready text document. Reranking then keeps the best of them in rank order.
    spread_candidates_per_document: int = Field(
        8, ge=1, le=40, validation_alias="SPREAD_CANDIDATES_PER_DOCUMENT"
    )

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
    # Page size when reading every chunk of one document (summaries, graph builds).
    opensearch_page_size: int = Field(500, ge=1, le=10_000, validation_alias="OPENSEARCH_PAGE_SIZE")
    # Chunk IDs per delete request when old or partly written chunks are removed by ID.
    opensearch_delete_batch: int = Field(
        1000, ge=1, le=10_000, validation_alias="OPENSEARCH_DELETE_BATCH"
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
    # Vector 0.3 / keyword 0.7, rechecked 2026-12-08 (owner kept it): on 56 novel questions, gold
    # quotes in the answer context were 87/94 at 0.3/0.7, 83/94 at 0.5/0.5, 82/94 at 0.7/0.3
    # (single-fact questions 20, 19, 17 of 20: exact names and words favor keyword search).
    retrieval_vector_weight: float = Field(0.3, validation_alias="RETRIEVAL_VECTOR_WEIGHT")
    retrieval_keyword_weight: float = Field(0.7, validation_alias="RETRIEVAL_KEYWORD_WEIGHT")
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
    # 30 s generation default, times out three times, and falls back to hybrid.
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
    # Multi-part questions (router multihop "yes", not spread): a small model splits the question
    # into at most QUESTION_SPLIT_MAX_PARTS short search questions; each is searched for
    # QUESTION_PART_CANDIDATES candidates and reranked on its own, and the rankings are taken in
    # turn with the whole question's. 2026-12-08: seven novel misses ranked 44 to past 200 for the
    # whole question (under any vector/keyword weights) and 1 to 7 for the part on its own.
    # QUESTION_SPLIT_MODEL empty means GEMINI_SUMMARY_MODEL.
    question_split_enabled: bool = Field(True, validation_alias="QUESTION_SPLIT_ENABLED")
    question_split_max_parts: int = Field(
        4, ge=1, le=6, validation_alias="QUESTION_SPLIT_MAX_PARTS"
    )
    question_part_candidates: int = Field(
        20, ge=1, le=100, validation_alias="QUESTION_PART_CANDIDATES"
    )
    question_split_model: str = Field("", validation_alias="QUESTION_SPLIT_MODEL")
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
    # NeMo Guardrails (app/guardrails/): a rail on each question, one on each /ask answer, and
    # a scan of each chunk at ingest. Empty GUARDRAILS_MODEL means GEMINI_SUMMARY_MODEL.
    # GUARDRAILS_DOC_SCAN: "flagged" sends only chunks that match an instruction-like pattern
    # to the model rail, "all" sends every chunk. GUARDRAILS_DOC_ACTION: "wrap" keeps a risky
    # chunk but marks it as untrusted for the answer model, "exclude" drops it from answers.
    guardrails_enabled: bool = Field(True, validation_alias="GUARDRAILS_ENABLED")
    # Question rails checked at the same time, chunks scanned at the same time at ingest, and
    # rail verdicts kept in memory.
    guardrails_question_workers: int = Field(
        8, ge=1, le=64, validation_alias="GUARDRAILS_QUESTION_WORKERS"
    )
    guardrails_doc_concurrency: int = Field(
        8, ge=1, le=64, validation_alias="GUARDRAILS_DOC_CONCURRENCY"
    )
    guardrails_cache_size: int = Field(4000, ge=0, validation_alias="GUARDRAILS_CACHE_SIZE")
    guardrails_model: str = Field("", validation_alias="GUARDRAILS_MODEL")
    guardrails_doc_scan: Literal["flagged", "all"] = Field(
        "flagged", validation_alias="GUARDRAILS_DOC_SCAN"
    )
    guardrails_doc_action: Literal["wrap", "exclude"] = Field(
        "wrap", validation_alias="GUARDRAILS_DOC_ACTION"
    )

    @property
    def is_cloud(self) -> bool:
        """True when the app runs in a cloud environment: any APP_MODE other than local."""
        return self.app_mode != "local"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings loaded from the environment."""
    return Settings()
