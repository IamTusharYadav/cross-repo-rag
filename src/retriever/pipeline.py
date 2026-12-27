import time
from typing import List, Optional
from src.db.vector_store import VectorStoreManager
from src.retriever.models import RetrievalConfig, RetrievalResult, RetrievalStageTrace
from src.retriever.encoder import EmbeddingService, CrossEncoderService
from src.retriever.search_engine import CodebaseSearchEngine
from src.retriever.repository_expander import RepositoryExpander
from src.retriever.operation_picker import OperationPicker
from src.retriever.query_decomposer import QueryDecomposer
from src.retriever.reranker import CodebaseReranker


class RetrieverPipeline:
    def __init__(
        self,
        vdb_manager: VectorStoreManager,
        embedder: EmbeddingService,
        cross_encoder: Optional[CrossEncoderService] = None,
        query_decomposer: Optional[QueryDecomposer] = None,
        operation_picker: Optional[OperationPicker] = None,
        config: Optional[RetrievalConfig] = None,
    ):
        self.config = config or RetrievalConfig()
        self.search_engine = CodebaseSearchEngine(vdb_manager, embedder)
        self.expander = RepositoryExpander(
            self.search_engine, query_decomposer, operation_picker
        )
        self.reranker = CodebaseReranker(cross_encoder)

    def retrieve(self, query: str) -> RetrievalResult:
        global_start = time.perf_counter()
        stage_traces: List[RetrievalStageTrace] = []

        # Baseline Candidate Aggregation Pass
        t_start = time.perf_counter()
        candidates = self.search_engine.query_candidates(query, self.config)
        stage_traces.append(
            RetrievalStageTrace(
                stage_name="candidate_generation",
                input_count=1,
                output_count=len(candidates),
                elapsed_ms=(time.perf_counter() - t_start) * 1000,
            )
        )

        # Cross-Repo Anchor Space Filling Pass
        t_start = time.perf_counter()
        input_size = len(candidates)
        candidates = self.expander.execute_expansion(query, candidates, self.config)
        stage_traces.append(
            RetrievalStageTrace(
                stage_name="repository_expansion",
                input_count=input_size,
                output_count=len(candidates),
                elapsed_ms=(time.perf_counter() - t_start) * 1000,
            )
        )

        # Re-scoring Execution
        t_start = time.perf_counter()
        input_size = len(candidates)
        final_docs = self.reranker.apply_reranking(query, candidates, self.config)
        stage_traces.append(
            RetrievalStageTrace(
                stage_name="reranking_chain",
                input_count=input_size,
                output_count=len(final_docs),
                elapsed_ms=(time.perf_counter() - t_start) * 1000,
            )
        )

        return RetrievalResult(
            query=query,
            config=self.config,
            retrieved_documents=final_docs,
            total_latency_ms=(time.perf_counter() - global_start) * 1000,
            stages=stage_traces,
        )
