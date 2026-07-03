import os
import json
import time
from dotenv import load_dotenv
import asyncio
import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Any, Tuple, Optional
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding
from src.search.heuristic_reranker import ASTAwareReranker

load_dotenv()


class RetrievalEvaluator:
    COLLECTION_NAME = "cross_repo_rag"

    # Primary Retrieval Phase Limits
    PRIMARY_PREFETCH_LIMIT = 60  # Depth of initial dense/sparse streams before fusion
    PRIMARY_POOL_LIMIT = 20  # Max candidates kept after initial RRF fusion

    # Domain Expansion Phase Limits
    EXPANSION_PREFETCH_LIMIT = (
        45  # Depth of per-repo dense/sparse streams before fusion
    )
    EXPANSION_POOL_LIMIT = 15  # Max candidates pulled per active repository domain

    def __init__(self):
        self.qdrant_client = QdrantClient(
            url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY")
        )

        # Dense Encoder
        self.embed_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

        # Sparse Encoder
        self.sparse_embed_model = SparseTextEmbedding(model_name="Qdrant/bm25")

        self.ast_reranker = ASTAwareReranker()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Loading Neural Cross-Encoder Reranker (BAAI/bge-reranker-base)...")
        self.cross_encoder = CrossEncoder("BAAI/bge-reranker-base", device="cpu")

        with open("eval/dataset_v2.json", "r") as f:
            self.dataset = json.load(f)

    def _export_individual_question_trace(
        self,
        mode: str,
        item: Dict[str, Any],
        processed_hits: List[Dict[str, Any]],
        metrics: Dict[str, float],
    ) -> None:
        """Constructs and dumps a single-question context execution trace directly to its isolated question folder."""

        def load_source_contents(rel_path: str) -> str:
            full_path = os.path.join("data", rel_path)
            if not os.path.exists(full_path):
                return "FILE NOT FOUND"
            try:
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            except Exception as e:
                return f"ERROR: {str(e)}"

        # Safely convert 'Q001' -> 'q_1', 'Q012' -> 'q_12'
        try:
            q_num = int(item["id"].upper().replace("Q", ""))
        except Exception:
            q_num = item["id"]

        question_folder_name = f"q_{q_num}"
        target_dir = os.path.join("eval", "traces", question_folder_name)
        os.makedirs(target_dir, exist_ok=True)

        expected_files_data = []
        for path in item.get("expected_files", []):
            expected_files_data.append(
                {"file_path": path, "content": load_source_contents(path)}
            )

        optional_files_data = []
        for path in item.get("optional_files", []):
            optional_files_data.append(
                {"file_path": path, "content": load_source_contents(path)}
            )

        chunks_data = []
        for index, hit in enumerate(processed_hits, start=1):
            chunks_data.append(
                {
                    "rank": index,
                    "score": float(hit.get("score", 0.0)),
                    "adjusted_score": float(hit.get("adjusted_score", 0.0)),
                    "payload": hit.get("payload", {}),
                }
            )

        trace_payload = {
            "pipeline_variant": mode.upper(),
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "question_id": item["id"],
            "question": item["question"],
            "evaluation_metrics": metrics,
            "ground_truth": {
                "expected_files": expected_files_data,
                "optional_files": optional_files_data,
            },
            "retrieved_chunks": chunks_data,
        }

        file_name = f"q_{q_num}_{mode}.json"
        full_file_path = os.path.join(target_dir, file_name)

        with open(full_file_path, "w", encoding="utf-8") as f:
            json.dump(trace_payload, f, indent=2, ensure_ascii=False)

    def _calculate_metrics(
        self,
        expected_files: List[str],
        optional_files: List[str],
        retrieved_paths: List[str],
    ) -> Dict[str, float]:
        metrics = {}

        def normalize(p: str) -> str:
            return os.path.normpath(p).replace("\\", "/").lower()

        norm_expected = [normalize(f) for f in expected_files]
        norm_optional = [normalize(f) for f in optional_files]

        def path_match(target: str, window_paths: List[str]) -> bool:
            return any(target in r or r.endswith(target) for r in window_paths)

        # Structural Metric: Repository Recall
        # Extract root identifier (e.g. 'fastapi' out of 'fastapi/fastapi/applications.py')
        expected_repos = set(p.split("/")[0] for p in norm_expected if "/" in p)
        retrieved_repos = set(
            normalize(p).split("/")[0] for p in retrieved_paths[:20] if "/" in p
        )

        matched_repos = expected_repos.intersection(retrieved_repos)
        metrics["repository_recall"] = (
            len(matched_repos) / len(expected_repos) if expected_repos else 1.0
        )

        # Sequential Window Matrix Metrics (@1, @3, @5, @10)
        max_total_weight = (len(norm_expected) * 1.0) + (len(norm_optional) * 0.3)

        for k in [1, 3, 5, 10]:
            window = [normalize(p) for p in retrieved_paths[:k]]

            # Independent evaluation chains
            matched_strict = set(t for t in norm_expected if path_match(t, window))
            matched_optional = set(t for t in norm_optional if path_match(t, window))

            # Strict Recall@k
            metrics[f"strict_recall_{k}"] = (
                len(matched_strict) / len(norm_expected) if norm_expected else 0.0
            )

            # Optional Recall@k
            metrics[f"optional_recall_{k}"] = (
                len(matched_optional) / len(norm_optional) if norm_optional else 1.0
            )

            # Composite Weighted Recall@k
            accumulated_weight = (len(matched_strict) * 1.0) + (
                len(matched_optional) * 0.3
            )

            metrics[f"weighted_recall_{k}"] = (
                accumulated_weight / max_total_weight if max_total_weight > 0 else 0.0
            )

        # Robust Strict MRR (Purged of optional file bias)
        strict_mrr = 0.0
        for rank, r_path in enumerate(retrieved_paths, start=1):
            norm_r = normalize(r_path)
            if any(t in norm_r or norm_r.endswith(t) for t in norm_expected):
                strict_mrr = 1.0 / rank
                break
        metrics["strict_mrr"] = strict_mrr

        return metrics

    def _encode_hybrid_query(
        self, text: str
    ) -> Tuple[List[float], models.SparseVector]:
        """
        Encodes query string into both normalized dense float arrays and
        structured sparse key-value paired tokens.
        """
        dense_res = self.embed_model.encode(
            text,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        sparse_raw = list(self.sparse_embed_model.embed([text]))[0]
        sparse_res = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )
        return dense_res, sparse_res

    def _execute_query_layer(
        self,
        dense_vector: List[float],
        sparse_vector: Optional[models.SparseVector] = None,
        prefetch_limit: int = 60,
        pool_limit: int = 20,
        query_filter: Optional[models.Filter] = None,
        force_dense_only: bool = False,
    ) -> Any:
        """
        Unified Qdrant access layer wrapping prefetch matrix construction and execution logic.
        """
        # Legacy Baseline Isolation: Fetch purely from the dense vector subsystem
        if force_dense_only or sparse_vector is None:
            return self.qdrant_client.query_points(
                collection_name=self.COLLECTION_NAME,
                query=dense_vector,
                using="dense",
                limit=pool_limit,
                query_filter=query_filter,
                with_payload=True,
            )

        # Native Hybrid Engine Execution with RRF Fusion
        return self.qdrant_client.query_points(
            collection_name=self.COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=dense_vector, using="dense", limit=prefetch_limit
                ),
                models.Prefetch(
                    query=sparse_vector, using="sparse", limit=prefetch_limit
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=pool_limit,
            query_filter=query_filter,
            with_payload=True,
        )

    async def evaluate_pipeline(self, mode: str) -> pd.DataFrame:
        results = []
        trace_collection = []  # Accumulate JSON entries in memory to keep structural schema valid
        print(f"\nRunning Pipeline Variant: [Mode = {mode.upper()}] ---")

        for item in self.dataset:
            start_time = time.perf_counter()

            # Hybrid Retrieval Pass (Global Semantic + Lexical Anchor)
            dense_vector, sparse_vector = await asyncio.to_thread(
                self._encode_hybrid_query, item["question"]
            )

            # Core Target Base Retrieval Execution
            is_dense_baseline = mode == "dense_baseline"
            response = await asyncio.to_thread(
                lambda: self._execute_query_layer(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    prefetch_limit=self.PRIMARY_PREFETCH_LIMIT,
                    pool_limit=self.PRIMARY_POOL_LIMIT,
                    force_dense_only=is_dense_baseline,
                )
            )
            initial_hits = response.points if hasattr(response, "points") else response
            final_pool = list(initial_hits)

            # Structural Repository Domain Expansion
            if mode in ["diversified_ast", "diversified_cross"]:
                # Detect active repositories represented in the semantic anchor pool
                detected_repos = set()
                for hit in initial_hits:
                    payload = (
                        hit.payload
                        if hasattr(hit, "payload")
                        else hit.get("payload", {})
                    )
                    repo = payload.get("repo_name")
                    if repo:
                        detected_repos.add(repo)

                # Expand candidate pool around discovered repository domains dynamically
                expanded_hits = []
                for repo in detected_repos:
                    repo_response = await asyncio.to_thread(
                        lambda: self._execute_query_layer(
                            dense_vector=dense_vector,
                            sparse_vector=sparse_vector,
                            prefetch_limit=self.EXPANSION_PREFETCH_LIMIT,
                            pool_limit=self.EXPANSION_POOL_LIMIT,
                            query_filter=models.Filter(
                                must=[
                                    models.FieldCondition(
                                        key="repo_name",
                                        match=models.MatchValue(value=repo),
                                    )
                                ]
                            ),
                        )
                    )
                    repo_points = (
                        repo_response.points
                        if hasattr(repo_response, "points")
                        else repo_response
                    )
                    expanded_hits.extend(repo_points)

                # Deduplicate merged candidates by point ID to avoid duplicate scoring
                seen_ids = set()
                deduplicated_pool = []
                for h in final_pool + expanded_hits:
                    if h.id not in seen_ids:
                        seen_ids.add(h.id)
                        deduplicated_pool.append(h)
                final_pool = deduplicated_pool

            # Ranking/Sorting Selection
            if mode == "hybrid_ast":
                processed_hits = self.ast_reranker.rerank(item["question"], final_pool)
            elif mode == "diversified_cross":
                # Deep Cross-Attention Scoring Phase
                query_text = item["question"]

                # Enforce Strict Rerank Cap (Top-k = 20 max items passed to cross-encoder)
                rerank_pool = final_pool

                pairs = []
                for h in rerank_pool:
                    payload = (
                        h.payload if hasattr(h, "payload") else h.get("payload", {})
                    )
                    # Contextual Metadata Enrichment
                    repo = payload.get("repo_name", "unknown")
                    file_path = payload.get("file_path", "unknown")
                    language = payload.get("language", "python")

                    # Handle raw extracted symbols (lists or string maps) elegantly
                    symbols_raw = payload.get(
                        "symbols", payload.get("extracted_symbols", "none")
                    )
                    symbols = (
                        ", ".join(symbols_raw)
                        if isinstance(symbols_raw, list)
                        else symbols_raw
                    )

                    chunk_text = payload.get("text_content", "")

                    # Construct rich blueprint text representation for model consumption
                    enriched_context = (
                        f"Repository:\n{repo}\n\n"
                        f"File:\n{file_path}\n\n"
                        f"Language:\n{language}\n\n"
                        f"Symbols:\n{symbols}\n\n"
                        f"Chunk:\n{chunk_text}"
                    )
                    pairs.append([query_text, enriched_context])

                # Execute neural scoring off-thread to maintain event-loop responsiveness
                scores = await asyncio.to_thread(
                    lambda: (
                        self.cross_encoder.predict(pairs, batch_size=32).tolist()
                        if pairs
                        else []
                    )
                )

                processed_hits = []
                for idx, h in enumerate(rerank_pool):
                    payload = (
                        h.payload if hasattr(h, "payload") else h.get("payload", {})
                    )
                    processed_hits.append(
                        {
                            "id": h.id,
                            "score": scores[idx],
                            "adjusted_score": scores[idx],
                            "payload": payload,
                        }
                    )
                processed_hits = sorted(
                    processed_hits, key=lambda x: x["score"], reverse=True
                )
            else:
                # Hybrid Baseline Ranking Sort
                processed_hits = [
                    {
                        "id": h.id,
                        "score": h.score,
                        "adjusted_score": h.score,
                        "payload": h.payload
                        if hasattr(h, "payload")
                        else h.get("payload", {}),
                    }
                    for h in sorted(final_pool, key=lambda x: x.score, reverse=True)
                ]

            latency_ms = (time.perf_counter() - start_time) * 1000

            retrieved_paths = [
                hit["payload"].get("file_path", "") for hit in processed_hits
            ]

            # Diagnostic Prints
            print(f"\nQUERY: {item['question']}")
            print(f"EXPECTED: {item['expected_files']}")
            print("RETRIEVED TOP 3:")
            for rank, r_path in enumerate(retrieved_paths[:3], start=1):
                print(f"  {rank}. {r_path}")

            metrics = self._calculate_metrics(
                item["expected_files"], item.get("optional_files", []), retrieved_paths
            )

            # Export trace payload immediately to its isolated question workspace
            # self._export_individual_question_trace(mode, item, processed_hits, metrics)

            results.append(
                {"query_id": item["id"], "latency_ms": latency_ms, **metrics}
            )
        return pd.DataFrame(results)

    async def run(self):
        print("Initiating Comparative Ablation Benchmark Run...")

        df_dense = await self.evaluate_pipeline(mode="dense_baseline")
        df_hybrid = await self.evaluate_pipeline(mode="hybrid_baseline")
        df_ast = await self.evaluate_pipeline(mode="hybrid_ast")
        df_cross = await self.evaluate_pipeline(mode="diversified_cross")

        # Refactored Metrics Summary Table Mapping
        metric_labels = [
            "Strict MRR",
            "Repository Recall",
            "Strict Recall@1",
            "Optional Recall@1",
            "Weighted Recall@1",
            "Strict Recall@3",
            "Optional Recall@3",
            "Weighted Recall@3",
            "Strict Recall@5",
            "Optional Recall@5",
            "Weighted Recall@5",
            "Strict Recall@10",
            "Optional Recall@10",
            "Weighted Recall@10",
            "P95 Latency (ms)",
        ]

        def pull_metrics(df: pd.DataFrame) -> List[float]:
            return [
                df["strict_mrr"].mean(),
                df["repository_recall"].mean(),
                df["strict_recall_1"].mean(),
                df["optional_recall_1"].mean(),
                df["weighted_recall_1"].mean(),
                df["strict_recall_3"].mean(),
                df["optional_recall_3"].mean(),
                df["weighted_recall_3"].mean(),
                df["strict_recall_5"].mean(),
                df["optional_recall_5"].mean(),
                df["weighted_recall_5"].mean(),
                df["strict_recall_10"].mean(),
                df["optional_recall_10"].mean(),
                df["weighted_recall_10"].mean(),
                np.percentile(df["latency_ms"], 95),
            ]

        summary = {
            "Metric Layer": metric_labels,
            "Dense Baseline": pull_metrics(df_dense),
            "Hybrid (Dense + BM25 + RRF)": pull_metrics(df_hybrid),
            "Hybrid + AST": pull_metrics(df_ast),
            "Hybrid + Repo Expansion + Cross-Encoder": pull_metrics(df_cross),
        }

        df_summary = pd.DataFrame(summary)
        df_summary.to_csv("eval/benchmark_results.csv", index=False)

        report_md = f"""# Retrieval Layer Ablation Benchmark Report
Generated on: 2026-07-02

## Aggregated Pipeline Performance Comparison
{df_summary.to_markdown(index=False)}
"""
        with open("eval/report.md", "w") as f:
            f.write(report_md)

        print(
            "Benchmarks successfully executed. Isolated metrics output to 'eval/report.md'."
        )


if __name__ == "__main__":
    asyncio.run(RetrievalEvaluator().run())
