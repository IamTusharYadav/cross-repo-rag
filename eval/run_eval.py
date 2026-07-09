import os
import json
import time
import shutil
import logging
import asyncio
from pathlib import Path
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
from src.retriever.query_decomposer import QueryDecomposer
from src.retriever.pipeline import RetrieverPipeline
from src.core.config import settings
from src.core.log_config import setup_logging
from src.core.timing import log_duration

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    def __init__(
        self, dataset_path: str = "eval/dataset_v4.json", with_decompose: bool = False
    ):
        self.dataset_path = dataset_path
        self.with_decompose = with_decompose
        try:
            with log_duration("eval_initialization"):
                self.vdb_manager = VectorStoreManager()
                self.embedder = EmbeddingService()
                self.cross_encoder = CrossEncoderService()
                # Only needed for the opt-in decomposition column; construction is
                # cheap (just API clients) and degrades if keys are absent.
                self.decomposer = QueryDecomposer() if with_decompose else None

                with open(dataset_path, "r", encoding="utf-8") as f:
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
        """File-level retrieval metrics.

        `retrieved_paths` is a per-CHUNK list, so we dedupe to unique files
        (preserving rank order) before scoring — otherwise several chunks of the
        same file fill a Recall@k window and shift ranks. Matching is exact on the
        normalised repo-relative path (ingestion and golden paths share the format).
        """
        metrics: Dict[str, float] = {}

        def normalize(p: str) -> str:
            return os.path.normpath(p).replace("\\", "/").lower()

        norm_expected = [normalize(f) for f in expected_files]
        norm_optional = [normalize(f) for f in optional_files]
        expected_set = set(norm_expected)
        optional_set = set(norm_optional)

        # Dedupe retrieved chunks -> ranked list of unique files.
        ranked_files: List[str] = []
        seen = set()
        for p in retrieved_paths:
            np_ = normalize(p)
            if np_ not in seen:
                seen.add(np_)
                ranked_files.append(np_)

        # Repository Recall over every retrieved file (not a fixed window).
        expected_repos = {p.split("/")[0] for p in norm_expected if "/" in p}
        retrieved_repos = {p.split("/")[0] for p in ranked_files if "/" in p}
        metrics["repository_recall"] = (
            len(expected_repos & retrieved_repos) / len(expected_repos)
            if expected_repos
            else 1.0
        )

        # Recall@k over unique files (exact match).
        max_total_weight = (len(norm_expected) * 1.0) + (len(norm_optional) * 0.3)
        for k in [1, 3, 5, 10]:
            window = set(ranked_files[:k])
            n_strict = len(expected_set & window)
            n_optional = len(optional_set & window)
            metrics[f"strict_recall_{k}"] = (
                n_strict / len(norm_expected) if norm_expected else 0.0
            )
            metrics[f"optional_recall_{k}"] = (
                n_optional / len(norm_optional) if norm_optional else 1.0
            )
            metrics[f"weighted_recall_{k}"] = (
                (n_strict * 1.0 + n_optional * 0.3) / max_total_weight
                if max_total_weight > 0
                else 0.0
            )

        # Strict MRR: reciprocal rank of the FIRST expected file.
        strict_mrr = 0.0
        for rank, f in enumerate(ranked_files, start=1):
            if f in expected_set:
                strict_mrr = 1.0 / rank
                break
        metrics["strict_mrr"] = strict_mrr

        # Complete MRR: reciprocal rank at which ALL expected files have appeared.
        # For multi-file (cross-repo) questions this genuinely requires every golden
        # file to be retrieved — 0 if any is missing from the results.
        remaining = set(expected_set)
        complete_mrr = 0.0
        for rank, f in enumerate(ranked_files, start=1):
            remaining.discard(f)
            if not remaining:
                complete_mrr = 1.0 / rank
                break
        metrics["complete_mrr"] = complete_mrr

        return metrics

    async def evaluate_pipeline(
        self, mode: str, config: RetrievalConfig
    ) -> pd.DataFrame:
        pipeline = RetrieverPipeline(
            vdb_manager=self.vdb_manager,
            embedder=self.embedder,
            cross_encoder=self.cross_encoder,
            query_decomposer=self.decomposer,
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

        # The canonical dataset writes eval/report.md (the always-current freeze);
        # any other dataset (e.g. the held-out set) writes its own report and does
        # NOT wipe the main traces or clobber report.md.
        dataset_stem = Path(self.dataset_path).stem
        is_main = dataset_stem == "dataset_v4"
        report_path = "eval/report.md" if is_main else f"eval/report_{dataset_stem}.md"

        # Clean-run hygiene: wipe stale per-question traces so an interrupted or
        # older-schema run can't leave orphaned files that skew later analysis.
        if is_main:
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
        allrepos_cfg = RetrievalConfig(
            search_strategy=SearchStrategy.HYBRID,
            expansion_strategy=ExpansionStrategy.ALL_REPOS,
            reranker_strategy=RerankerStrategy.NONE,
        )
        cross_cfg = RetrievalConfig(
            search_strategy=SearchStrategy.HYBRID,
            expansion_strategy=ExpansionStrategy.REPOSITORY,
            reranker_strategy=RerankerStrategy.CROSS_ENCODER,
        )

        # High-level pipeline processing timing checks remain perfectly intact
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

        with log_duration("eval_pipeline_batch", mode="hybrid_all_repos"):
            df_allrepos = await self.evaluate_pipeline(
                mode="hybrid_all_repos", config=allrepos_cfg
            )

        with log_duration("eval_pipeline_batch", mode="expansion_cross_encoder"):
            df_cross = await self.evaluate_pipeline(
                mode="expansion_cross_encoder", config=cross_cfg
            )

        # Ordered columns. Default freeze keeps exactly these five; the opt-in
        # decomposition column appends last so report.md's shape is unchanged
        # unless --with-decompose is passed.
        column_dfs = {
            "Dense Baseline": df_dense,
            "Hybrid (Dense + BM25 + RRF)": df_hybrid,
            "Hybrid + Repo Expansion": df_expansion,
            "Hybrid + All-Repos Expansion": df_allrepos,
            "Hybrid + Repo Expansion + Cross-Encoder": df_cross,
        }

        if self.with_decompose:
            decompose_cfg = RetrievalConfig(
                search_strategy=SearchStrategy.DENSE,
                expansion_strategy=ExpansionStrategy.DECOMPOSE,
                reranker_strategy=RerankerStrategy.NONE,
            )
            with log_duration("eval_pipeline_batch", mode="dense_decompose"):
                column_dfs[
                    "Dense + Query Decomposition"
                ] = await self.evaluate_pipeline(
                    mode="dense_decompose", config=decompose_cfg
                )

        metric_labels = [
            "Strict MRR",
            "Complete MRR (all files)",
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
                df["complete_mrr"].mean(),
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

        summary = {"Metric Layer": metric_labels}
        for name, df in column_dfs.items():
            summary[name] = pull_metrics(df)

        df_summary = pd.DataFrame(summary)

        # Strict-MRR split by question category (fastapi / qdrant / cross-repo).
        # The cross-repo row is the project's differentiating headline number.
        configs = column_dfs
        category_order = ["fastapi", "qdrant", "cross-repo"]

        def category_table(metric: str) -> pd.DataFrame:
            rows = []
            for cat in category_order:
                row = {"Category": cat}
                for name, df in configs.items():
                    sub = df[df["category"] == cat]
                    row[name] = (
                        round(sub[metric].mean(), 4) if len(sub) else float("nan")
                    )
                rows.append(row)
            return pd.DataFrame(rows)

        df_split = category_table("strict_mrr")
        df_split_complete = category_table("complete_mrr")

        report_md = f"""# Retrieval Layer Ablation Benchmark Report
Generated on: {time.strftime("%Y-%m-%d")}

Embedding model: `{settings.DENSE_EMBEDDING_MODEL}` | Collection: `{settings.COLLECTION_NAME}`

Dataset: `{self.dataset_path}` ({len(self.dataset)} questions). Retrieval-only
metrics (no LLM generation). File-level exact matching against golden files;
retrieved chunks are deduped to unique files before scoring.

- **Strict MRR** — reciprocal rank of the first golden file.
- **Complete MRR** — reciprocal rank at which *all* golden files appear (0 if any
  is missing); for cross-repo questions this requires both repositories.

## Aggregated Pipeline Performance Comparison
{df_summary.to_markdown(index=False)}

## Strict MRR by Question Category
{df_split.to_markdown(index=False)}

## Complete MRR by Question Category (all golden files retrieved)
{df_split_complete.to_markdown(index=False)}
"""
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        if is_main:
            # Archive a timestamped copy so every freeze keeps a defensible
            # baseline for before/after comparison (report.md stays current).
            archive_dir = os.path.join("eval", "archive")
            os.makedirs(archive_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            model_slug = settings.DENSE_EMBEDDING_MODEL.split("/")[-1].replace(".", "-")
            archive_name = f"report_{stamp}_{model_slug}.md"
            with open(
                os.path.join(archive_dir, archive_name), "w", encoding="utf-8"
            ) as f:
                f.write(report_md)
            logger.info(
                f"Benchmarks executed. Traces + '{report_path}' written; "
                f"baseline archived to eval/archive/{archive_name}."
            )
        else:
            logger.info(f"Benchmarks executed. Report written to '{report_path}'.")


if __name__ == "__main__":
    import argparse

    setup_logging()
    parser = argparse.ArgumentParser(description="Retrieval ablation benchmark.")
    parser.add_argument(
        "--dataset",
        default="eval/dataset_v4.json",
        help="Eval dataset JSON (default: eval/dataset_v4.json). "
        "Use eval/dataset_v4_holdout.json for the held-out check.",
    )
    parser.add_argument(
        "--with-decompose",
        action="store_true",
        help="Add the 'Dense + Query Decomposition' column (LLM sub-queries per "
        "repo). Off by default so the canonical freeze needs no LLM/API keys.",
    )
    args = parser.parse_args()
    asyncio.run(
        RetrievalEvaluator(
            dataset_path=args.dataset, with_decompose=args.with_decompose
        ).run()
    )
