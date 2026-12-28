import json
import logging
import time
import asyncio
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.db.vector_store import VectorStoreManager
from src.retriever.encoder import EmbeddingService, CrossEncoderService
from src.retriever.models import (
    RetrievalConfig,
    SearchStrategy,
    ExpansionStrategy,
    RerankerStrategy,
    RetrievalResult,
    RetrievedDocument,
)
from src.retriever.operation_picker import OperationPicker
from src.retriever.pipeline import RetrieverPipeline
from src.generation.generator import LLMGenerator
from src.generation.models import GenerationResult

from src.api.errors import register_exception_handlers
from src.core.config import settings
from src.core.exceptions import BaseRAGException
from src.core.log_config import setup_logging
from src.core.timing import log_duration

setup_logging()
logger = logging.getLogger(__name__)

# Global core component handles
vector_store_manager: Optional[VectorStoreManager] = None
embedder_service: Optional[EmbeddingService] = None
cross_encoder_service: Optional[CrossEncoderService] = None
retrieval_pipeline: Optional[RetrieverPipeline] = None
generator_service: Optional[LLMGenerator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads models, connects Qdrant, and wires the retrieval + generation pipeline.

    Initialization failures are logged and the API starts degraded; /health
    reports the degraded state instead of the process dying on boot.
    """
    global vector_store_manager, embedder_service, cross_encoder_service
    global retrieval_pipeline, generator_service
    logger.info("Starting up Cross-Repo RAG API...")

    try:
        with log_duration("api_startup_init"):
            vector_store_manager = VectorStoreManager()
            vector_store_manager.init_collection()

            embedder_service = EmbeddingService()

            reranker_strategy = RerankerStrategy(settings.RERANKER_STRATEGY)
            # LINKED follows GraphQL operations between the dashboard and the backend:
            # 7 of 10 two-project questions got every file they need, against 0 of 10
            # for REPOSITORY (eval/saleor_report.md). Reranker stays env-driven.
            production_config = RetrievalConfig(
                search_strategy=SearchStrategy.HYBRID,
                expansion_strategy=ExpansionStrategy.LINKED,
                reranker_strategy=reranker_strategy,
            )

            # Only pay the cross-encoder's RAM/startup cost when the configured
            # strategy actually uses it. The default strategy ("none") does not:
            # the ablation showed the cross-encoder hurts MRR here (Benchmark E).
            if reranker_strategy in (
                RerankerStrategy.CROSS_ENCODER,
                RerankerStrategy.AST_AND_CROSS_ENCODER,
            ):
                cross_encoder_service = CrossEncoderService()

            retrieval_pipeline = RetrieverPipeline(
                vdb_manager=vector_store_manager,
                embedder=embedder_service,
                cross_encoder=cross_encoder_service,
                operation_picker=OperationPicker(),
                config=production_config,
            )

            generator_service = LLMGenerator()
            logger.info("All components initialized. API ready to serve requests.")
    except Exception:
        logger.critical(
            "Fatal exception during API initialization; starting degraded.",
            exc_info=True,
        )
    yield
    logger.info("Shutting down Cross-Repo RAG API.")


app = FastAPI(
    title="Cross-Repo RAG Engine API",
    description="Multi-repository code search and question answering server.",
    version=settings.VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)


# Rate limiting — cap abusive traffic on the public LLM-backed endpoints so a
# script cannot drain the LLM API quota or pin the box. Behind the Caddy reverse
# proxy the socket peer is the proxy, so the real client IP is the first hop in
# X-Forwarded-For; fall back to the socket address when unproxied (local dev).
def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    return forwarded.split(",")[0].strip() if forwarded else get_remote_address(request)


limiter = Limiter(key_func=_client_ip)
app.state.limiter = limiter


# A few hundred answers use up the daily AI budget, so one visitor can't have them all.
QUESTIONS_PER_DAY = 60


async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    if exc.limit.limit.GRANULARITY.name == "day":
        message = "You've reached today's limit of questions. Come back tomorrow."
    else:
        message = "That's a lot of questions at once. Wait a minute and try again."
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"error": {"code": "RAG_TOO_MANY_QUESTIONS", "message": message}},
    )


app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)


# Input / Output Data Contract Layouts
class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        max_length=1000,
        description="A question about the indexed projects.",
    )

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The question is empty.")
        return value


class IntegratedRAGPayload(BaseModel):
    query: str
    answer: str
    supporting_symbols: List[str]
    limitations: List[str]
    used_documents: List[RetrievedDocument]
    llm_latency_ms: float
    total_pipeline_latency_ms: float
    model_name: str
    prompt_tokens: int


# Answers already paid for, shared by all visitors. The index never changes while the
# API runs, so an answer stays valid until the next deploy.
# ponytail: in memory for one process, move to SQLite if the API ever runs several.
answer_cache: dict[str, IntegratedRAGPayload] = {}
MAX_CACHED_ANSWERS = 500


# API Routes
@app.get("/health", status_code=status.HTTP_200_OK)
async def service_health_check():
    """Reports whether the vector store, retriever, and generator initialized."""
    is_ready = (
        vector_store_manager is not None
        and retrieval_pipeline is not None
        and generator_service is not None
    )
    logger.debug(
        f"Health check invoked. System status: {'healthy' if is_ready else 'degraded'}"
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
@limiter.limit(f"10/minute;{QUESTIONS_PER_DAY}/day")
async def process_codebase_query(request: Request, payload: QueryRequest):
    """
    Executes an end-to-end multi-repository code search, builds context within the token budget,
    and runs the text generation cascade.
    """
    if not retrieval_pipeline or not generator_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retriever or generator is not initialized (service is starting up or degraded).",
        )

    question = payload.query.strip()
    if question in answer_cache:
        logger.info("Answered from cache")
        return answer_cache[question]

    start_total_perf = time.perf_counter()
    # Never log the question itself: visitors may paste private code or details.
    logger.info("Query received (%d characters)", len(question))

    try:
        # Retrieve candidate chunks (list of RetrievedDocument).
        with log_duration("api_query_retrieval_stage"):
            retrieval_trace: RetrievalResult = await asyncio.to_thread(
                retrieval_pipeline.retrieve, question
            )
        retrieved_docs = retrieval_trace.retrieved_documents
        logger.info(f"Retrieved {len(retrieved_docs)} chunks.")

        # Generate the answer from the retrieved chunks.
        with log_duration(
            "api_query_generation_stage", token_budget_docs=len(retrieved_docs)
        ):
            gen_result: GenerationResult = await asyncio.to_thread(
                generator_service.generate,
                query=question,
                documents=retrieved_docs,
            )

        total_delta = (time.perf_counter() - start_total_perf) * 1000
        logger.info(f"Query processing completed in {total_delta:.2f}ms.")

        # Per-query audit record (no question, answer or source text).
        logger.info(
            "query_audit %s",
            json.dumps(
                {
                    "citations": sorted({d.file_path for d in gen_result.used_documents}),
                    "latency_ms": {
                        "total": round(total_delta, 2),
                        "llm": round(gen_result.llm_latency_ms, 2),
                        "retrieval": round(retrieval_trace.total_latency_ms, 2),
                    },
                    "model_name": gen_result.model_name,
                    "prompt_tokens": gen_result.prompt_tokens,
                },
                default=str,
            ),
        )

        # Build the response.
        result = IntegratedRAGPayload(
            query=question,
            answer=gen_result.answer,
            supporting_symbols=gen_result.supporting_symbols,
            limitations=gen_result.limitations,
            used_documents=gen_result.used_documents,
            llm_latency_ms=round(gen_result.llm_latency_ms, 2),
            total_pipeline_latency_ms=round(total_delta, 2),
            model_name=gen_result.model_name,
            prompt_tokens=gen_result.prompt_tokens,
        )
        if len(answer_cache) >= MAX_CACHED_ANSWERS:
            answer_cache.pop(next(iter(answer_cache)))
        answer_cache[question] = result
        return result

    except BaseRAGException:
        # Domain errors (e.g. LLMProviderError) carry their own HTTP mapping;
        # let the registered exception handlers translate them.
        raise
    except Exception:
        logger.exception("Query processing failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the query.",
        )


class RetrievalPayload(BaseModel):
    query: str
    documents: List[RetrievedDocument]
    retrieval_latency_ms: float
    document_count: int


@app.post("/retrieve", response_model=RetrievalPayload, status_code=status.HTTP_200_OK)
@limiter.limit(f"30/minute;{QUESTIONS_PER_DAY * 3}/day")
async def retrieve_context(request: Request, payload: QueryRequest):
    """Retrieval-only: returns ranked code chunks without writing an answer.

    Serves the eval harness, the dashboard's retrieval inspector, and any caller
    that wants candidate chunks. The only AI call is the small one that picks operations.
    """
    if not retrieval_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retriever is not initialized (service is starting up or degraded).",
        )

    try:
        with log_duration("api_retrieve_stage"):
            retrieval_trace: RetrievalResult = await asyncio.to_thread(
                retrieval_pipeline.retrieve, payload.query
            )
    except BaseRAGException:
        raise
    except Exception:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while retrieving context.",
        )

    docs = retrieval_trace.retrieved_documents
    return RetrievalPayload(
        query=payload.query,
        documents=docs,
        retrieval_latency_ms=round(retrieval_trace.total_latency_ms, 2),
        document_count=len(docs),
    )


@app.get("/metrics", status_code=status.HTTP_200_OK)
async def get_system_telemetry():
    """Exposes the actual runtime configuration (models, cascade) of this instance."""
    logger.debug("System metadata parameters requested.")
    cascade = (
        [f"Bedrock/{model}" for model, *_ in settings.LLM_CASCADE]
        if generator_service
        else []
    )
    reranker_active = cross_encoder_service is not None
    config = retrieval_pipeline.config if retrieval_pipeline else None
    return {
        "repositories": settings.INDEXED_REPOS,
        "dense_model": settings.DENSE_EMBEDDING_MODEL,
        "sparse_model": settings.SPARSE_EMBEDDING_MODEL,
        "search_strategy": config.search_strategy.value if config else None,
        "expansion_strategy": config.expansion_strategy.value if config else None,
        "reranker_strategy": settings.RERANKER_STRATEGY,
        "reranker_model": settings.RERANKER_MODEL if reranker_active else None,
        "llm_cascade": cascade,
    }
