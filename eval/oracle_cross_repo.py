"""Oracle diagnostic for cross-repo Complete-MRR gap.

Question it answers: for each cross-repo golden that the RAW question misses,
does a hand-written FOCUSED per-repo sub-query (aimed at the concept the golden
file embodies, not the integration) surface it?

- If yes -> LLM query decomposition is worth building.
- If no  -> the golden is a synthetic framework-file label; reframe the dataset.

Read-only: repo-scoped searches against the live collection via the existing
`CodebaseSearchEngine.search_by_repo`. Writes nothing (prints a table).

Run: python -m eval.oracle_cross_repo
"""

import os
import json
from typing import Optional

from src.db.vector_store import VectorStoreManager
from src.retriever.encoder import EmbeddingService
from src.retriever.search_engine import CodebaseSearchEngine
from src.retriever.models import RetrievalConfig, SearchStrategy, ExpansionStrategy, RerankerStrategy
from src.core.log_config import setup_logging

# Depth generous enough to separate "unretrievable" from "retrievable-but-deep".
DEPTH = 25

# One focused sub-query per repo, per cross-repo question. Each targets the
# concept its golden file embodies in isolation (framework mechanism vs Qdrant
# operation) rather than the cross-library integration the raw question phrases.
SUBQUERIES = {
    "Q021": {
        "fastapi": "FastAPI application lifespan startup shutdown async context manager",
        "qdrant-client": "AsyncQdrantClient asynchronous client initialization connection",
    },
    "Q022": {
        "fastapi": "FastAPI APIRouter path operation route endpoint handler",
        "qdrant-client": "QdrantClient search query points vector similarity",
    },
    "Q023": {
        "fastapi": "FastAPI dependency injection Depends resolve dependant",
        "qdrant-client": "QdrantClient client instance connection",
    },
    "Q024": {
        "fastapi": "FastAPI jsonable_encoder serialize object to JSON response",
        "qdrant-client": "convert Qdrant record payload to dict serialization",
    },
    "Q025": {
        "fastapi": "FastAPI BackgroundTasks run background work after response",
        "qdrant-client": "AsyncQdrantClient async upsert points",
    },
    "Q026": {
        "fastapi": "FastAPI exception handler HTTP error response handling",
        "qdrant-client": "Qdrant HTTP API exception error response",
    },
    "Q027": {
        "fastapi": "FastAPI streaming request body file upload endpoint",
        "qdrant-client": "batch upload upsert points uploader",
    },
    "Q028": {
        "fastapi": "FastAPI async path operation coroutine endpoint await",
        "qdrant-client": "AsyncQdrantClient async client methods await",
    },
    "Q029": {
        "fastapi": "FastAPI application startup event initialization lifespan",
        "qdrant-client": "QdrantClient client connection open initialization",
    },
    "Q030": {
        "fastapi": "FastAPI dependency injection Depends shared resource",
        "qdrant-client": "AsyncQdrantClient async client dependency",
    },
}


def normalize(p: str) -> str:
    return os.path.normpath(p).replace("\\", "/").lower()


def rank_of(golden: str, docs) -> Optional[int]:
    """1-indexed rank of `golden` in docs deduped to unique files, else None."""
    target = normalize(golden)
    seen = set()
    rank = 0
    for d in docs:
        f = normalize(d.file_path)
        if f in seen:
            continue
        seen.add(f)
        rank += 1
        if f == target:
            return rank
    return None


def fmt(rank: Optional[int]) -> str:
    return f"#{rank}" if rank is not None else "MISS"


def main() -> None:
    setup_logging()
    with open("eval/dataset_v4.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)
    cross = [q for q in dataset if q.get("category") == "cross-repo"]

    engine = CodebaseSearchEngine(VectorStoreManager(), EmbeddingService())
    cfg = RetrievalConfig(
        search_strategy=SearchStrategy.DENSE,  # matches shipped production config
        expansion_strategy=ExpansionStrategy.NONE,
        reranker_strategy=RerankerStrategy.NONE,
        expansion_depth_per_repo=DEPTH,
    )

    print(f"\nOracle: raw vs focused per-repo sub-query, Dense, depth={DEPTH}\n")
    header = f"{'QID':5} {'repo':13} {'golden':45} {'raw':>6} {'focus':>6}"
    print(header)
    print("-" * len(header))

    raw_complete = 0
    focus_complete = 0
    recovered = []  # goldens the raw query missed but focus surfaced

    for item in cross:
        qid = item["id"]
        subs = SUBQUERIES[qid]
        raw_ranks, focus_ranks = [], []
        for golden in item["expected_files"]:
            repo = golden.split("/")[0]
            raw_docs = engine.search_by_repo(item["question"], repo, cfg)
            foc_docs = engine.search_by_repo(subs[repo], repo, cfg)
            r_raw = rank_of(golden, raw_docs)
            r_foc = rank_of(golden, foc_docs)
            raw_ranks.append(r_raw)
            focus_ranks.append(r_foc)
            if r_raw is None and r_foc is not None:
                recovered.append((qid, golden, r_foc))
            short = "/".join(golden.split("/")[1:])
            print(f"{qid:5} {repo:13} {short:45} {fmt(r_raw):>6} {fmt(r_foc):>6}")

        if all(r is not None for r in raw_ranks):
            raw_complete += 1
        if all(r is not None for r in focus_ranks):
            focus_complete += 1

    n = len(cross)
    print("\n" + "=" * len(header))
    print(f"Complete (BOTH goldens in top-{DEPTH}):  raw {raw_complete}/{n}   focused {focus_complete}/{n}")
    if recovered:
        print(f"\nGoldens the raw query MISSED but a focused sub-query surfaced ({len(recovered)}):")
        for qid, golden, r in recovered:
            print(f"  {qid}  {golden}  @ #{r}")
    else:
        print("\nNo goldens were recovered by focusing (raw misses stay missing).")
    print(
        "\nRead: recovered goldens => query decomposition is worth building; "
        "goldens that stay MISS under focus => synthetic labels, reframe the dataset."
    )


if __name__ == "__main__":
    main()
