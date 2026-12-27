"""How often is the AI given every piece of code a two-project question needs?

Searches a local index of Saleor and builds the real prompt. "linked" makes one small paid AI call
per question to choose the operations; the answer itself is not written.
A question passes only if the prompt contains each piece listed under "needs" in saleor_questions.json.

    python eval/run_saleor.py <data folder> practice|test [strategy ...]
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def missing(needs, documents):
    return [
        group[0]["file"].rsplit("/", 1)[-1]
        for group in needs
        if not any(d.file_path == a["file"] and a["contains"] in d.chunk_text for a in group for d in documents)
    ]


def main(folder, which, strategies):
    os.environ.update(
        QDRANT_URL="", QDRANT_API_KEY="", LOG_LEVEL="WARNING"
    )
    sys.path.insert(0, str(ROOT))
    from src.core.config import settings

    assert not settings.QDRANT_URL, "refusing: a remote database is configured"
    from src.db.vector_store import VectorStoreManager
    from src.generation.prompt_builder import PromptBuilder
    from src.retriever.encoder import EmbeddingService
    from src.retriever.operation_picker import OperationPicker
    from src.retriever.models import RerankerStrategy, RetrievalConfig
    from src.retriever.pipeline import RetrieverPipeline

    VectorStoreManager.LOCAL_QDRANT_PATH = str(Path(folder) / "qdrant")
    store, embedder, prompt = VectorStoreManager(), EmbeddingService(), PromptBuilder()
    picker = OperationPicker()
    questions = [
        q for q in json.loads((ROOT / "eval/saleor_questions.json").read_text("utf-8"))["questions"] if q["set"] == which
    ]
    for strategy in strategies:
        config = RetrievalConfig(expansion_strategy=strategy, reranker_strategy=RerankerStrategy.NONE)
        pipeline = RetrieverPipeline(store, embedder, operation_picker=picker, config=config)
        passed, began = 0, time.time()
        for q in questions:
            found = pipeline.retrieve(q["question"]).retrieved_documents
            _, used, _ = prompt.build_context(q["question"], found)
            gaps, anywhere = missing(q["needs"], used), missing(q["needs"], found)
            passed += not gaps
            print(f"  {q['id']:4}{'ok  ' if not gaps else 'MISS'} {len(used)} pieces; not given: {gaps}; not even found: {anywhere}")
        print(f"{strategy}: {passed} of {len(questions)}, {(time.time() - began) / len(questions):.1f}s each\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["repository", "linked"])
