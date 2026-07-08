import re
from typing import List, Optional
from src.retriever.models import RetrievalConfig, RerankerStrategy, RetrievedDocument
from src.retriever.encoder import CrossEncoderService


class CodebaseReranker:
    """Re-scores retrieved candidates.

    Score authority is kept to ONE scale per stage to avoid the classic bug of
    summing incompatible ranges (RRF fusion scores ~0.02, path-token bonuses
    ~0.15, cross-encoder logits ~[-10, 10]):

      * When the cross-encoder runs, its raw logit is the SOLE final sort key.
        The AST keyword bonus is applied only as a tiebreaker on exact logit ties.
      * Without the cross-encoder, candidates keep their fusion (dense_score)
        order, with the AST bonus again as a tiebreaker.
    """

    def __init__(self, cross_encoder_service: Optional[CrossEncoderService] = None):
        self.cross_encoder = cross_encoder_service

    def apply_reranking(
        self, query: str, documents: List[RetrievedDocument], config: RetrievalConfig
    ) -> List[RetrievedDocument]:
        strategy = config.reranker_strategy
        if strategy == RerankerStrategy.NONE or not documents:
            return documents

        scored_docs = list(documents)

        # AST keyword bonus (path/symbol overlap). Stored separately from
        # rerank_score; only ever used to break ties.
        if strategy in (RerankerStrategy.AST, RerankerStrategy.AST_AND_CROSS_ENCODER):
            self._apply_ast_bonus(query, scored_docs)

        use_cross_encoder = (
            strategy
            in (RerankerStrategy.CROSS_ENCODER, RerankerStrategy.AST_AND_CROSS_ENCODER)
            and self.cross_encoder is not None
        )

        if use_cross_encoder:
            # Cap the pool to the strongest fusion candidates, then let the
            # cross-encoder logit be the sole authority over that pool.
            scored_docs.sort(key=lambda d: d.dense_score or 0.0, reverse=True)
            scored_docs = scored_docs[: config.rerank_pool_size]
            self._apply_neural_cross_encoder(query, scored_docs)
            scored_docs.sort(key=lambda d: (d.rerank_score, d.ast_bonus), reverse=True)
            return scored_docs

        # No cross-encoder: preserve fusion order, break ties with the AST bonus.
        scored_docs.sort(
            key=lambda d: (d.dense_score or 0.0, d.ast_bonus), reverse=True
        )
        return scored_docs

    def _apply_ast_bonus(
        self, query: str, documents: List[RetrievedDocument]
    ) -> None:
        # Identifier-like tokens only (len >= 3) so query filler ("the", "a",
        # "do", "is") does not manufacture spurious path matches.
        query_tokens = {t for t in re.findall(r"\w+", query.lower()) if len(t) >= 3}
        for doc in documents:
            bonus = 0.0
            path_tokens = set(re.findall(r"\w+", doc.file_path.lower()))
            bonus += 0.15 * len(query_tokens & path_tokens)
            if doc.symbol_name and doc.symbol_name.lower() in query_tokens:
                bonus += 0.25
            doc.ast_bonus = bonus

    def _apply_neural_cross_encoder(
        self, query: str, documents: List[RetrievedDocument]
    ) -> None:
        pairs = [[query, doc.chunk_text] for doc in documents]
        scores = self.cross_encoder.predict_scores(pairs)
        for doc, score in zip(documents, scores):
            doc.rerank_score = score
