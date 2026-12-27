from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class SearchStrategy(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class ExpansionStrategy(str, Enum):
    NONE = "none"
    REPOSITORY = "repository"
    ALL_REPOS = "all_repos"
    # LLM rewrites the query into one focused sub-query per relevant repo, each
    # retrieved repo-scoped and interleaved. Fixes the cross-repo completeness gap
    # ALL_REPOS could not: the raw query misses the non-dominant repo's golden
    # entirely (oracle diagnosis), a focused sub-query recovers it.
    DECOMPOSE = "decompose"
    # Searches every repo, then follows shared GraphQL operations from each hit to
    # the code on the other side. For a dashboard and the backend it calls.
    LINKED = "linked"


class RerankerStrategy(str, Enum):
    NONE = "none"
    AST = "ast"
    CROSS_ENCODER = "cross_encoder"
    AST_AND_CROSS_ENCODER = "ast_cross_encoder"


class RetrievalConfig(BaseModel):
    search_strategy: SearchStrategy = SearchStrategy.HYBRID
    expansion_strategy: ExpansionStrategy = ExpansionStrategy.REPOSITORY
    reranker_strategy: RerankerStrategy = RerankerStrategy.AST_AND_CROSS_ENCODER
    primary_limit: int = 25
    expansion_depth_per_repo: int = 10
    # Candidates handed to the cross-encoder. The pool (primary + expansion) is
    # trimmed to the strongest fusion candidates before neural reranking to bound
    # latency; the review's guidance is ~25.
    rerank_pool_size: int = 25


class RetrievedDocument(BaseModel):
    id: str
    repo: str
    file_path: str
    chunk_id: str
    chunk_text: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    language: str = "python"
    symbol_name: Optional[str] = None
    chunk_type: str = "code"  # "code", "markdown", "docstring"
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None
    # Lightweight path/symbol keyword bonus. Kept separate from rerank_score so
    # it never gets summed with cross-encoder logits (incompatible scales); it is
    # used only as a tiebreaker in the final sort.
    ast_bonus: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalStageTrace(BaseModel):
    stage_name: str
    input_count: int
    output_count: int
    elapsed_ms: float


class RetrievalResult(BaseModel):
    query: str
    config: RetrievalConfig
    retrieved_documents: List[RetrievedDocument]
    total_latency_ms: float
    stages: List[RetrievalStageTrace]
