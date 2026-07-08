from pathlib import Path
from typing import List, Optional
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
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_URL: Optional[str] = None

    # Collection Names
    COLLECTION_NAME: str = "cross_repo_rag"

    # LLM Cascade Keys. Optional: LLMGenerator skips providers whose key is missing.
    GROQ_API_KEY: Optional[str] = None
    CEREBRAS_API_KEY: Optional[str] = None

    # Model Configurations
    DENSE_EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    SPARSE_EMBEDDING_MODEL: str = "Qdrant/bm25"
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"

    # Retrieval Configuration. The production reranker strategy is env-driven so
    # the deployed API can enable/disable the cross-encoder without a code change.
    # One of: none, ast, cross_encoder, ast_cross_encoder.
    # Default is "none": the ablation in eval/report.md shows the cross-encoder
    # HURTS strict MRR (0.36 -> 0.24) and adds ~8s P95 latency on this corpus, so
    # it is not shipped. See docs/decisions.md (Benchmark E).
    RERANKER_STRATEGY: str = "none"

    # CORS: origins allowed to call the API from a browser (Streamlit / any UI
    # served on a different host). Comma-separated in the env, e.g.
    # CORS_ORIGINS="http://localhost:8501,https://demo.example.com".
    CORS_ORIGINS: List[str] = Field(default_factory=lambda: ["*"])

    # Paths
    LOG_DIR: Path = Field(default=PROJECT_ROOT / "logs")
    DATA_DIR: Path = Field(default=PROJECT_ROOT / "data")
    DB_PATH: Path = Field(default=PROJECT_ROOT / "data" / "ingestion_state.db")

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
