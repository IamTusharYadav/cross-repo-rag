FROM python:3.10-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
# CPU-only torch. The default Linux wheel pulls in ~3 GB of CUDA libraries that a
# server without a GPU never uses, and that filled its disk during a deploy.
RUN pip install -r requirements.txt torch==2.12.1+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Bake the embedding models into the image so the first query is not a cold
# download. Dense model = the production code-specific embedder (see config.py /
# docs/decisions.md Decision 12). The cross-encoder is intentionally not
# pre-fetched: it is disabled by default.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('flax-sentence-embeddings/st-codesearch-distilroberta-base')" \
 && python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"

COPY . .

EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
