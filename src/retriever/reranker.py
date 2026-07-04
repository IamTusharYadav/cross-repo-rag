import re
from typing import List, Optional
from src.retriever.models import RetrievalConfig, RerankerStrategy, RetrievedDocument
from src.retriever.encoder import CrossEncoderService


class CodebaseReranker:
    def __init__(self, cross_encoder_service: Optional[CrossEncoderService] = None):
        self.cross_encoder = cross_encoder_service

    def apply_reranking(
        self, query: str, documents: List[RetrievedDocument], config: RetrievalConfig
    ) -> List[RetrievedDocument]:
        strategy = config.reranker_strategy
        if strategy == RerankerStrategy.NONE or not documents:
            return documents

        scored_docs = list(documents)

        # Execution Step 1: Run code structural token expansion passes
        if strategy in [RerankerStrategy.AST, RerankerStrategy.AST_AND_CROSS_ENCODER]:
            scored_docs = self._apply_ast_heuristics(query, scored_docs)

        # Execution Step 2: Run neural cross-attention context evaluation passes
        if (
            strategy
            in [RerankerStrategy.CROSS_ENCODER, RerankerStrategy.AST_AND_CROSS_ENCODER]
            and self.cross_encoder
        ):
            scored_docs = self._apply_neural_cross_encoder(query, scored_docs)

        scored_docs.sort(
            key=lambda d: (
                d.rerank_score if d.rerank_score is not None else (d.dense_score or 0.0)
            ),
            reverse=True,
        )
        return scored_docs

    def _apply_ast_heuristics(
        self, query: str, documents: List[RetrievedDocument]
    ) -> List[RetrievedDocument]:
        query_tokens = set(re.findall(r"\w+", query.lower()))
        for doc in documents:
            base_score = doc.dense_score or 0.5

            path_tokens = set(re.findall(r"\w+", doc.file_path.lower()))
            matches = query_tokens.intersection(path_tokens)
            if matches:
                base_score += 0.15 * len(matches)

            if doc.symbol_name and doc.symbol_name.lower() in query_tokens:
                base_score += 0.25

            doc.rerank_score = base_score
        return documents

    def _apply_neural_cross_encoder(
        self, query: str, documents: List[RetrievedDocument]
    ) -> List[RetrievedDocument]:
        pairs = [[query, doc.chunk_text] for doc in documents]
        scores = self.cross_encoder.predict_scores(pairs)

        for doc, score in zip(documents, scores):
            if doc.rerank_score is not None:
                doc.rerank_score = (doc.rerank_score * 0.3) + (score * 0.7)
            else:
                doc.rerank_score = score
        return documents
