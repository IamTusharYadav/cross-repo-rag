from pathlib import Path
from typing import List, Optional, Tuple
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# Dynamically locate the project root (cross-repo-rag/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    # Project Metadata
    PROJECT_NAME: str = "Cross-Repo RAG"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(default="development", validation_alias="ENV")
    LOG_LEVEL: str = "INFO"

    # Qdrant Vector DB Settings. Optional: when QDRANT_URL is unset,
    # VectorStoreManager falls back to a local persistent instance.
    # Keys use repr=False so a traceback that prints Settings cannot leak them.
    QDRANT_API_KEY: Optional[str] = Field(default=None, repr=False)
    QDRANT_URL: Optional[str] = None

    # Collection Names. Production = the code-specific model's collection (see
    # DENSE_EMBEDDING_MODEL). To revert to bge, set this back to "cross_repo_rag".
    COLLECTION_NAME: str = "cross_repo_rag_codesearch"

    # Amazon Bedrock. Optional: without a key, search works but answers don't.
    BEDROCK_API_KEY: Optional[str] = Field(default=None, repr=False)
    BEDROCK_REGION: str = "eu-central-1"

    # Tried in order until one answers: (model id, API path, USD per million input
    # tokens, USD per million output tokens). The path and the regions differ by
    # model, so copy both from its model card. Models get retired; if answers degrade:
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html
    LLM_CASCADE: List[Tuple[str, str, float, float]] = [
        ("google.gemma-4-31b", "/openai/v1", 0.168, 0.48),
        ("openai.gpt-oss-120b", "/v1", 0.20, 0.79),
    ]
    LLM_DAILY_BUDGET_USD: float = 0.50
    # Includes the model's hidden reasoning tokens, so leave room above the length
    # of the answer itself.
    LLM_MAX_OUTPUT_TOKENS: int = 2500

    # Model Configurations
    # Production dense model: code-specific, won the A/B vs bge-base
    # (Strict MRR +19%, cross-repo +57%, and faster — it's distilled).
    # To revert to the general baseline, swap this trio back:
    #   DENSE_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
    #   COLLECTION_NAME       = "cross_repo_rag"
    #   DENSE_MAX_SEQ_LENGTH  = None
    DENSE_EMBEDDING_MODEL: str = "flax-sentence-embeddings/st-codesearch-distilroberta-base"
    SPARSE_EMBEDDING_MODEL: str = "Qdrant/bm25"
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"

    # Some HF models (e.g. jinaai/jina-embeddings-v2-base-code) ship custom
    # modeling code that SentenceTransformer only runs with trust_remote_code=True.
    # Default off (bge needs no remote code); enable per-run via env for an
    # embedding-model A/B.
    TRUST_REMOTE_CODE: bool = False

    # Cap on tokens the dense model encodes per chunk. st-codesearch defaults to a
    # 128-token window; we force 512 so it sees full chunks AND matches the indexed
    # vectors (queries must use the same length as ingestion). None = model default
    # (bge-base is natively 512, so a bge revert can leave this None or 512).
    DENSE_MAX_SEQ_LENGTH: Optional[int] = 512

    # Retrieval Configuration. The production reranker strategy is env-driven so
    # the deployed API can enable/disable the cross-encoder without a code change.
    # One of: none, ast, cross_encoder, ast_cross_encoder.
    # Default is "none": the ablation in eval/report.md shows the cross-encoder
    # HURTS strict MRR (0.36 -> 0.24) and adds ~8s P95 latency on this corpus, so
    # it is not shipped. See docs/decisions.md (Benchmark E).
    RERANKER_STRATEGY: str = "none"

    # Repositories present in the collection. The ALL_REPOS expansion strategy
    # queries each of these so cross-repo questions are guaranteed a per-repo slot
    # (the REPOSITORY strategy only re-queries repos already in the primary pool
    # and bails when fewer than two are, structurally missing the second repo).
    INDEXED_REPOS: List[str] = Field(
        default_factory=lambda: ["fastapi", "qdrant-client"]
    )

    # CORS: origins allowed to call the API from a browser (the website / any UI
    # served on a different host). Comma-separated in the env, e.g.
    # CORS_ORIGINS="http://localhost:8501,https://demo.example.com".
    CORS_ORIGINS: List[str] = Field(default_factory=lambda: ["*"])

    # Paths
    LOG_DIR: Path = Field(default=PROJECT_ROOT / "logs")
    DATA_DIR: Path = Field(default=PROJECT_ROOT / "data")
    DB_PATH: Path = Field(default=PROJECT_ROOT / "data" / "ingestion_state.db")
    BUDGET_DB_PATH: Path = Field(default=PROJECT_ROOT / "data" / "llm_budget.db")

    # Pydantic configuration configuration
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        # If an environment variable is set in the OS terminal, override the .env file
        extra="ignore",
    )


# Instantiate a single, global settings object to import across the app
settings = Settings()

# Post-Initialization Directory Safety
settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
