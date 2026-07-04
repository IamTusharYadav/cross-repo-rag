import logging
import time
from typing import List, Optional, Any
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.db.vector_store import VectorStoreManager
from src.retriever.encoder import EmbeddingService, CrossEncoderService
from src.retriever.models import (
    RetrievalConfig,
    SearchStrategy,
    ExpansionStrategy,
    RerankerStrategy,
    RetrievalResult,
)
from src.retriever.pipeline import RetrieverPipeline
from src.generation.generator import LLMGenerator
from src.generation.models import GenerationResult

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("cross_repo_rag_api")

app = FastAPI(
    title="Cross-Repo RAG Engine API",
    description="Enterprise multi-repository synthesis and contextual codebase reasoning server.",
    version="1.0.0",
)

# Global core component handles
vector_store_manager: Optional[VectorStoreManager] = None
embedder_service: Optional[EmbeddingService] = None
cross_encoder_service: Optional[CrossEncoderService] = None
retrieval_pipeline: Optional[RetrieverPipeline] = None
generator_service: Optional[LLMGenerator] = None


@app.on_event("startup")
def initialize_core_pipeline():
    """Idempotently sets up structural data systems and cascading inferencing clients."""
    global vector_store_manager, retrieval_pipeline, generator_service
    logger.info("Starting up Cross-Repo RAG core service fabric...")

    try:
        vector_store_manager = VectorStoreManager(collection_name="cross_repo_rag")
        vector_store_manager.init_collection()

        embedder_service = EmbeddingService()
        cross_encoder_service = CrossEncoderService()

        production_config = RetrievalConfig(
            search_strategy=SearchStrategy.HYBRID,
            expansion_strategy=ExpansionStrategy.REPOSITORY,
            reranker_strategy=RerankerStrategy.AST,
        )

        retrieval_pipeline = RetrieverPipeline(
            vdb_manager=vector_store_manager,
            embedder=embedder_service,
            cross_encoder=cross_encoder_service,
            config=production_config,
        )

        generator_service = LLMGenerator()
        logger.info(
            "All engine blocks initialized successfully. Ready to receive operational traffic."
        )
    except Exception as e:
        logger.critical(
            f"Fatal exception during initialization pipeline sequence: {str(e)}",
            exc_info=True,
        )


# Input / Output Data Contract Layouts
class QueryRequest(BaseModel):
    query: str = Field(
        ..., description="The cross-library developer prompt or technical question."
    )


class IntegratedRAGPayload(BaseModel):
    query: str
    answer: str
    supporting_symbols: List[str]
    limitations: List[str]
    used_documents: List[Any]
    llm_latency_ms: float
    total_pipeline_latency_ms: float
    model_name: str
    prompt_tokens: int


# API Routes
@app.get("/health", status_code=status.HTTP_200_OK)
async def service_health_check():
    """Provides validation monitoring of active underlying database and inferencing runtimes."""
    is_ready = (
        vector_store_manager is not None
        and retrieval_pipeline is not None
        and generator_service is not None
    )
    return {
        "status": "healthy" if is_ready else "degraded",
        "timestamp": time.time(),
        "subsystems": {
            "qdrant_client_connected": vector_store_manager is not None,
            "hybrid_retriever_active": retrieval_pipeline is not None,
            "inference_cascade_ready": generator_service is not None,
        },
    }


@app.post("/query", response_model=IntegratedRAGPayload, status_code=status.HTTP_200_OK)
async def process_codebase_query(request: QueryRequest):
    """
    Executes an end-to-end multi-repository code search, builds context within the token budget,
    and runs the text generation cascade.
    """
    if not retrieval_pipeline or not generator_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Core engines are currently uninitialized or running in a degraded isolation state.",
        )

    start_total_perf = time.perf_counter()
    logger.info(
        f"Received production analysis query processing request: '{request.query}'"
    )

    try:
        # Returns raw text chunks aligned with your `RetrievedDocument` schema mapping
        retrieval_trace: RetrievalResult = retrieval_pipeline.retrieve(request.query)
        retrieved_docs = retrieval_trace.retrieved_documents

        # Route candidate text components to the cascading LLM generator
        gen_result: GenerationResult = generator_service.generate(
            query=request.query, documents=retrieved_docs
        )

        total_delta = (time.perf_counter() - start_total_perf) * 1000

        # Formulate the comprehensive response payload
        return IntegratedRAGPayload(
            query=request.query,
            answer=gen_result.answer,
            supporting_symbols=gen_result.supporting_symbols,
            limitations=gen_result.limitations,
            used_documents=gen_result.used_documents,
            llm_latency_ms=round(gen_result.llm_latency_ms, 2),
            total_pipeline_latency_ms=round(total_delta, 2),
            model_name=gen_result.model_name,
            prompt_tokens=gen_result.prompt_tokens,
        )

    except Exception as e:
        logger.error(
            f"Execution failure inside request-response processing boundary: {str(e)}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unhandled operational error occurred during processing: {str(e)}",
        )


@app.get("/metrics", status_code=status.HTTP_200_OK)
async def get_system_telemetry():
    """Exposes processing metrics and configuration parameters."""
    return {
        "active_environments": ["FastAPI", "Qdrant Python SDK"],
        "dense_embedding_dimension": 768,
        "dense_model": "BAAI/bge-base-en-v1.5",
        "sparse_model": "Qdrant/bm25",
        "cascading_routing_nodes": [
            "Groq/llama-3.3-70b-versatile",
            "Cerebras/gpt-oss-120b",
            "Cerebras/gemma-3-31b",
        ],
    }
