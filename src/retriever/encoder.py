import logging
from typing import List
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding
from qdrant_client import models as qmodels

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(
        self,
        dense_model_name: str = "BAAI/bge-base-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
    ):
        logger.info(f"Warming dense embeddings: {dense_model_name}")
        self.dense_model = SentenceTransformer(dense_model_name)
        logger.info(f"Warming sparse embeddings: {sparse_model_name}")
        self.sparse_model = SparseTextEmbedding(model_name=sparse_model_name)

    def encode_dense(self, text: str) -> List[float]:
        return self.dense_model.encode(text, normalize_embeddings=True).tolist()

    def encode_sparse(self, text: str) -> qmodels.SparseVector:
        raw_embedding = list(self.sparse_model.embed([text]))[0]
        return qmodels.SparseVector(
            indices=raw_embedding.indices.tolist(),
            values=raw_embedding.values.tolist(),
        )


class CrossEncoderService:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        logger.info(f"Warming neural cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name)

    def predict_scores(
        self, pairs: List[List[str]], batch_size: int = 32
    ) -> List[float]:
        if not pairs:
            return []
        return self.model.predict(pairs, batch_size=batch_size, max_length=512).tolist()
