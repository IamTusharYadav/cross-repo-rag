from typing import List, Any
from qdrant_client.http import models as qmodels
from src.db.vector_store import VectorStoreManager
from src.retriever.models import RetrievalConfig, SearchStrategy, RetrievedDocument
from src.retriever.encoder import EmbeddingService


class CodebaseSearchEngine:
    def __init__(self, vdb_manager: VectorStoreManager, embedder: EmbeddingService):
        self.vdb = vdb_manager
        self.embedder = embedder
        self.collection_name = self.vdb.collection_name

    def parse_point(self, point: Any) -> RetrievedDocument:
        """Public parsing utility to convert Qdrant storage points to domain models."""
        payload = point.payload or {}
        return RetrievedDocument(
            id=str(point.id),
            repo=payload.get("repo_name", payload.get("repo", "unknown")),
            file_path=payload.get("file_path", "unknown"),
            chunk_id=payload.get("chunk_id", ""),
            chunk_text=payload.get("text_content", ""),
            # The chunk's own range; start_line/end_line cover the whole class.
            start_line=payload.get("chunk_start_line", payload.get("start_line")),
            end_line=payload.get("chunk_end_line", payload.get("end_line")),
            language=payload.get("language", "python"),
            symbol_name=payload.get("name"),
            chunk_type=payload.get("chunk_type", "code"),
            dense_score=float(point.score) if point.score is not None else None,
            metadata=payload,
        )

    def query_candidates(
        self, query_text: str, config: RetrievalConfig
    ) -> List[RetrievedDocument]:
        prefetch_tasks = []
        strategy = config.search_strategy

        if strategy in [SearchStrategy.DENSE, SearchStrategy.HYBRID]:
            dense_vec = self.embedder.encode_dense(query_text)
            prefetch_tasks.append(
                qmodels.Prefetch(
                    query=dense_vec, using="dense", limit=config.primary_limit * 2
                )
            )

        if strategy in [SearchStrategy.SPARSE, SearchStrategy.HYBRID]:
            sparse_vec = self.embedder.encode_sparse(query_text)
            prefetch_tasks.append(
                qmodels.Prefetch(
                    query=sparse_vec, using="sparse", limit=config.primary_limit * 2
                )
            )

        if not prefetch_tasks:
            raise ValueError(f"Unknown or inactive search strategy: {strategy}")

        results = self.vdb.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch_tasks,
            query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
            limit=config.primary_limit,
            with_payload=True,
        )
        return [self.parse_point(pt) for pt in results.points]

    def search_by_repo(
        self, query_text: str, repo_name: str, config: RetrievalConfig
    ) -> List[RetrievedDocument]:
        """Scoped search wrapper preventing external components from writing Qdrant filters."""
        prefetch_tasks = []
        strategy = config.search_strategy

        repo_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="repo_name", match=qmodels.MatchValue(value=repo_name)
                )
            ]
        )

        # The filter must be applied inside each Prefetch so both candidate
        # pathways are repo-scoped BEFORE fusion. Passing it only at the top
        # level would fuse unfiltered candidates first. NOTE: the kwarg is
        # query_filter, not filter - query_points accepts **kwargs, so a wrong
        # name is silently swallowed and the search runs unfiltered.
        if strategy in [SearchStrategy.DENSE, SearchStrategy.HYBRID]:
            dense_vec = self.embedder.encode_dense(query_text)
            prefetch_tasks.append(
                qmodels.Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=repo_filter,
                    limit=config.expansion_depth_per_repo,
                )
            )

        if strategy in [SearchStrategy.SPARSE, SearchStrategy.HYBRID]:
            sparse_vec = self.embedder.encode_sparse(query_text)
            prefetch_tasks.append(
                qmodels.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    filter=repo_filter,
                    limit=config.expansion_depth_per_repo,
                )
            )

        results = self.vdb.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch_tasks,
            query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
            query_filter=repo_filter,
            limit=config.expansion_depth_per_repo,
            with_payload=True,
        )
        return [self.parse_point(pt) for pt in results.points]
