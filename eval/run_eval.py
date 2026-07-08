import os
import json
import time
import shutil
import logging
import asyncio
import numpy as np
import pandas as pd
from typing import List, Dict, Any

from src.db.vector_store import VectorStoreManager
from src.retriever.models import (
    RetrievalConfig,
    SearchStrategy,
    ExpansionStrategy,
    RerankerStrategy,
    RetrievalResult,
)
from src.retriever.encoder import EmbeddingService, CrossEncoderService
from src.retriever.pipeline import RetrieverPipeline
from src.core.config import settings
from src.core.log_config import setup_logging
from src.core.timing import log_duration

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    def __init__(self):
        try:
            with log_duration("eval_initialization"):
                self.vdb_manager = VectorStoreManager()
                self.embedder = EmbeddingService()
                self.cross_encoder = CrossEncoderService()

                with open("eval/dataset_v3.json", "r") as f:
                    self.dataset = json.load(f)
        except Exception as e:
            logger.critical(
                "Failed to initialize Evaluation Engine dependencies. Aborting benchmark execution.",
                exc_info=True,
            )
            raise RuntimeError("Evaluation suite startup failure") from e

    def _export_individual_question_trace(
        self,
        mode: str,
        item: Dict[str, Any],
        retrieval_trace: RetrievalResult,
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
        for index, doc in enumerate(retrieval_trace.retrieved_documents, start=1):
            chunks_data.append(
                {
                    "rank": index,
                    "score": float(doc.dense_score or 0.0),
                    "adjusted_score": float(doc.rerank_score or doc.dense_score or 0.0),
                    "id": doc.id,
                    "repo": doc.repo,
                    "file_path": doc.file_path,
                    "start_line": doc.start_line,
                    "end_line": doc.end_line,
                    "symbol_name": doc.symbol_name,
                    "chunk_type": doc.chunk_type,
                    "payload": doc.metadata,
                }
            )

        # Map internal engine telemetries out to trace file logs
        internal_stages = [
            {
                "stage_name": stage.stage_name,
                "input_count": stage.input_count,
                "output_count": stage.output_count,
                "elapsed_ms": stage.elapsed_ms,
            }
            for stage in retrieval_trace.stages
        ]

        trace_payload = {
            "pipeline_variant": mode.upper(),
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "question_id": item["id"],
            "question": item["question"],
            "total_latency_ms": retrieval_trace.total_latency_ms,
            "engine_stage_telemetry": internal_stages,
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

    @staticmethod
    def _calculate_metrics(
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

        # Strict MRR
        strict_mrr = 0.0
        for rank, r_path in enumerate(retrieved_paths, start=1):
            norm_r = normalize(r_path)
            if any(t in norm_r or norm_r.endswith(t) for t in norm_expected):
                strict_mrr = 1.0 / rank
                break
        metrics["strict_mrr"] = strict_mrr

        return metrics

    async def evaluate_pipeline(
        self, mode: str, config: RetrievalConfig
    ) -> pd.DataFrame:
        pipeline = RetrieverPipeline(
            vdb_manager=self.vdb_manager,
            embedder=self.embedder,
            cross_encoder=self.cross_encoder,
            config=config,
        )

        results = []
        logger.info(f"Running Pipeline Variant: [Mode = {mode.upper()}] ---")

        for item in self.dataset:
            # Safely offload the heavy synchronous retrieval thread pool block to prevent event-loop choking
            retrieval_trace = await asyncio.to_thread(
                pipeline.retrieve, item["question"]
            )

            retrieved_paths = [
                doc.file_path for doc in retrieval_trace.retrieved_documents
            ]

            # Per-question diagnostics; full detail lives in the trace files.
            logger.info(
                f"[{item['id']}] expected={item['expected_files']} "
                f"top3={retrieved_paths[:3]}"
            )

            metrics = self._calculate_metrics(
                item["expected_files"], item.get("optional_files", []), retrieved_paths
            )

            # Export individual trace immediately into its isolated debug question workspace folder
            self._export_individual_question_trace(mode, item, retrieval_trace, metrics)

            results.append(
                {
                    "query_id": item["id"],
                    "category": item.get("category", "uncategorized"),
                    "latency_ms": retrieval_trace.total_latency_ms,
                    **metrics,
                }
            )
        return pd.DataFrame(results)

    async def run(self):
        logger.info("Initiating Comparative Ablation Benchmark Run...")

        # Clean-run hygiene: wipe stale per-question traces so an interrupted or
        # older-schema run can't leave orphaned files that skew later analysis.
        traces_dir = os.path.join("eval", "traces")
        if os.path.isdir(traces_dir):
            shutil.rmtree(traces_dir)
        os.makedirs(traces_dir, exist_ok=True)

        # Clean incremental ablation: each config adds exactly ONE component over
        # the previous, so the marginal effect of BM25 fusion, cross-repo
        # expansion, and the cross-encoder can each be read off in isolation.
        dense_cfg = RetrievalConfig(
            search_strategy=SearchStrategy.DENSE,
            expansion_strategy=ExpansionStrategy.NONE,
            reranker_strategy=RerankerStrategy.NONE,
        )
        hybrid_cfg = RetrievalConfig(
            search_strategy=SearchStrategy.HYBRID,
            expansion_strategy=ExpansionStrategy.NONE,
            reranker_strategy=RerankerStrategy.NONE,
        )
        expansion_cfg = RetrievalConfig(
            search_strategy=SearchStrategy.HYBRID,
            expansion_strategy=ExpansionStrategy.REPOSITORY,
            reranker_strategy=RerankerStrategy.NONE,
        )
        cross_cfg = RetrievalConfig(
            search_strategy=SearchStrategy.HYBRID,
            expansion_strategy=ExpansionStrategy.REPOSITORY,
            reranker_strategy=RerankerStrategy.CROSS_ENCODER,
        )

        # High-level pipeline processing timing checks remain perfectly intact!
        with log_duration("eval_pipeline_batch", mode="dense_baseline"):
            df_dense = await self.evaluate_pipeline(
                mode="dense_baseline", config=dense_cfg
            )

        with log_duration("eval_pipeline_batch", mode="hybrid_baseline"):
            df_hybrid = await self.evaluate_pipeline(
                mode="hybrid_baseline", config=hybrid_cfg
            )

        with log_duration("eval_pipeline_batch", mode="hybrid_expansion"):
            df_expansion = await self.evaluate_pipeline(
                mode="hybrid_expansion", config=expansion_cfg
            )

        with log_duration("eval_pipeline_batch", mode="expansion_cross_encoder"):
            df_cross = await self.evaluate_pipeline(
                mode="expansion_cross_encoder", config=cross_cfg
            )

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
            "Hybrid + Repo Expansion": pull_metrics(df_expansion),
            "Hybrid + Repo Expansion + Cross-Encoder": pull_metrics(df_cross),
        }

        df_summary = pd.DataFrame(summary)

        # Strict-MRR split by question category (fastapi / qdrant / cross-repo).
        # The cross-repo row is the project's differentiating headline number.
        configs = {
            "Dense Baseline": df_dense,
            "Hybrid (Dense + BM25 + RRF)": df_hybrid,
            "Hybrid + Repo Expansion": df_expansion,
            "Hybrid + Repo Expansion + Cross-Encoder": df_cross,
        }
        category_order = ["fastapi", "qdrant", "cross-repo"]
        split_rows = []
        for cat in category_order:
            row = {"Category": cat}
            for name, df in configs.items():
                sub = df[df["category"] == cat]
                row[name] = round(sub["strict_mrr"].mean(), 4) if len(sub) else float("nan")
            split_rows.append(row)
        df_split = pd.DataFrame(split_rows)

        report_md = f"""# Retrieval Layer Ablation Benchmark Report
Generated on: {time.strftime("%Y-%m-%d")}

Embedding model: `{settings.DENSE_EMBEDDING_MODEL}` | Collection: `{settings.COLLECTION_NAME}`

Dataset: `eval/dataset_v3.json` ({len(self.dataset)} questions). Retrieval-only
metrics (no LLM generation). File-level strict matching against golden files.

## Aggregated Pipeline Performance Comparison
{df_summary.to_markdown(index=False)}

## Strict MRR by Question Category
{df_split.to_markdown(index=False)}
"""
        with open("eval/report.md", "w") as f:
            f.write(report_md)

        # Archive a timestamped copy so every run keeps a defensible baseline for
        # before/after comparison (report.md itself is the always-current one).
        archive_dir = os.path.join("eval", "archive")
        os.makedirs(archive_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        model_slug = settings.DENSE_EMBEDDING_MODEL.split("/")[-1].replace(".", "-")
        archive_name = f"report_{stamp}_{model_slug}.md"
        with open(os.path.join(archive_dir, archive_name), "w") as f:
            f.write(report_md)

        logger.info(
            "Benchmarks executed. Traces + 'eval/report.md' written; "
            f"baseline archived to eval/archive/{archive_name}."
        )


if __name__ == "__main__":
    setup_logging()
    asyncio.run(RetrievalEvaluator().run())
