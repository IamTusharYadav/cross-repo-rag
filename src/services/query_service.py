import time
import json
from typing import List
from pathlib import Path
from pydantic import BaseModel

from src.retriever.pipeline import RetrieverPipeline
from src.retriever.models import RetrievalResult, RetrievedDocument
from src.generation.generator import BaseGenerator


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
        log_destination: str = "data/query_logs.jsonl",
    ):
        self.pipeline = pipeline
        self.generator = generator
        self.log_path = Path(log_destination)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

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
        """Rich telemetry logging for debugging and observability."""
        log_payload = {
            "timestamp": time.time(),
            "query": response.query,
            "citations": response.citations,
            "confidence": response.retrieval_confidence,
            "latency": {
                "total_ms": response.total_latency_ms,
                "llm_ms": response.llm_latency_ms,
                "retrieval_ms": response.retrieval_trace.total_latency_ms,
            },
            "retriever_config": response.retrieval_trace.config.dict(),
            "model_name": response.model_name,
            "prompt_tokens": response.prompt_tokens,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_payload) + "\n")
