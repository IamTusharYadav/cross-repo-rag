import time
import json
import logging
from typing import List
from pydantic import BaseModel

from src.retriever.pipeline import RetrieverPipeline
from src.retriever.models import RetrievalResult, RetrievedDocument
from src.generation.generator import BaseGenerator

from src.core.timing import log_duration

logger = logging.getLogger(__name__)


class CompleteAppResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    supporting_symbols: List[str]
    limitations: List[str]
    retrieval_confidence: float  # Computed internally
    total_latency_ms: float
    llm_latency_ms: float
    model_name: str
    prompt_tokens: int
    retrieval_trace: RetrievalResult


class QueryService:
    def __init__(
        self,
        pipeline: RetrieverPipeline,
        generator: BaseGenerator,
    ):
        with log_duration("query_service_init"):
            self.pipeline = pipeline
            self.generator = generator
        logger.info("Query orchestration service started")

    def _compute_retrieval_confidence(
        self, used_docs: List[RetrievedDocument]
    ) -> float:
        """Computes a deterministic confidence score based on retrieval signals."""
        if not used_docs:
            return 0.0

        # Example formula: average of the top 3 reranker scores.
        # (Assuming your cross-encoder outputs logits mapped to 0-1, or standard similarity scores)
        top_k = 3
        scores = [
            doc.rerank_score
            if doc.rerank_score is not None
            else (doc.dense_score or 0.0)
            for doc in used_docs[:top_k]
        ]
        return sum(scores) / len(scores)

    def process_query(self, query_text: str) -> CompleteAppResponse:
        start_time = time.perf_counter()

        # Retrieve
        retrieval_result = self.pipeline.retrieve(query_text)

        # Generate
        gen_result = self.generator.generate(
            query_text, retrieval_result.retrieved_documents
        )

        # Synthesize Citations & Confidence
        # Map deterministically used documents back to their unique file paths
        deterministic_citations = list(
            {doc.file_path for doc in gen_result.used_documents}
        )
        confidence = self._compute_retrieval_confidence(gen_result.used_documents)

        total_latency = (time.perf_counter() - start_time) * 1000

        response = CompleteAppResponse(
            query=query_text,
            answer=gen_result.answer,
            citations=deterministic_citations,
            supporting_symbols=gen_result.supporting_symbols,
            limitations=gen_result.limitations,
            retrieval_confidence=confidence,
            total_latency_ms=total_latency,
            llm_latency_ms=gen_result.llm_latency_ms,
            model_name=gen_result.model_name,
            prompt_tokens=gen_result.prompt_tokens,
            retrieval_trace=retrieval_result,
        )

        # Audit Logging
        self._audit_log(response)
        return response

    def _audit_log(self, response: CompleteAppResponse):
        """Structured per-query telemetry, emitted through the central logging config.

        Deliberately excludes answer text and document contents: the record is
        for latency/quality observability, not a response archive.
        """
        log_payload = {
            "query": response.query,
            "citations": response.citations,
            "confidence": response.retrieval_confidence,
            "latency": {
                "total_ms": response.total_latency_ms,
                "llm_ms": response.llm_latency_ms,
                "retrieval_ms": response.retrieval_trace.total_latency_ms,
            },
            "retriever_config": response.retrieval_trace.config.model_dump(),
            "model_name": response.model_name,
            "prompt_tokens": response.prompt_tokens,
        }
        logger.info(f"query_audit {json.dumps(log_payload, default=str)}")
