# Retrieval Layer Ablation Benchmark Report

> From the first version, which covered FastAPI and the Qdrant client. For the current site see [`saleor_report.md`](saleor_report.md).

Generated on: 2026-07-09

Embedding model: `flax-sentence-embeddings/st-codesearch-distilroberta-base` | Collection: `cross_repo_rag_codesearch`

Dataset: `eval/dataset_v4.json` (30 questions). Retrieval-only
metrics (no LLM generation). File-level exact matching against golden files;
retrieved chunks are deduped to unique files before scoring.

- **Strict MRR** — reciprocal rank of the first golden file.
- **Complete MRR** — reciprocal rank at which *all* golden files appear (0 if any
  is missing); for cross-repo questions this requires both repositories.

## Aggregated Pipeline Performance Comparison
| Metric Layer             |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + All-Repos Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-------------------------|-----------------:|------------------------------:|--------------------------:|-------------------------------:|------------------------------------------:|
| Strict MRR               |         0.451178 |                      0.424762 |                 0.444577  |                      0.404325  |                                 0.40386   |
| Complete MRR (all files) |         0.28578  |                      0.279762 |                 0.283651  |                      0.261151  |                                 0.245556  |
| Repository Recall        |         0.916667 |                      0.983333 |                 0.983333  |                      1         |                                 0.983333  |
| Strict Recall@1          |         0.233333 |                      0.216667 |                 0.233333  |                      0.216667  |                                 0.15      |
| Optional Recall@1        |         0.127778 |                      0.105556 |                 0.0944444 |                      0.0888889 |                                 0.0944444 |
| Weighted Recall@1        |         0.196711 |                      0.180383 |                 0.184211  |                      0.174133  |                                 0.131781  |
| Strict Recall@3          |         0.5      |                      0.383333 |                 0.416667  |                      0.333333  |                                 0.433333  |
| Optional Recall@3        |         0.222222 |                      0.227778 |                 0.227778  |                      0.188889  |                                 0.211111  |
| Weighted Recall@3        |         0.408966 |                      0.335072 |                 0.360713  |                      0.287783  |                                 0.362618  |
| Strict Recall@5          |         0.533333 |                      0.566667 |                 0.583333  |                      0.466667  |                                 0.533333  |
| Optional Recall@5        |         0.338889 |                      0.3      |                 0.3       |                      0.233333  |                                 0.322222  |
| Weighted Recall@5        |         0.468402 |                      0.481924 |                 0.494745  |                      0.39295   |                                 0.470391  |
| Strict Recall@10         |         0.65     |                      0.716667 |                 0.716667  |                      0.666667  |                                 0.7       |
| Optional Recall@10       |         0.444444 |                      0.405556 |                 0.405556  |                      0.327778  |                                 0.388889  |
| Weighted Recall@10       |         0.585498 |                      0.614013 |                 0.614013  |                      0.553874  |                                 0.596269  |
| P95 Latency (ms)         |        74.3089   |                     74.9743   |               220.417     |                    220.954     |                             12399.2       |

## Strict MRR by Question Category
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + All-Repos Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-----------|-----------------:|------------------------------:|--------------------------:|-------------------------------:|------------------------------------------:|
| fastapi    |           0.475  |                        0.3343 |                    0.3426 |                         0.3013 |                                    0.3478 |
| qdrant     |           0.4361 |                        0.555  |                    0.555  |                         0.5389 |                                    0.4394 |
| cross-repo |           0.4424 |                        0.385  |                    0.4361 |                         0.3728 |                                    0.4244 |

## Complete MRR by Question Category (all golden files retrieved)
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + All-Repos Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-----------|-----------------:|------------------------------:|--------------------------:|-------------------------------:|------------------------------------------:|
| fastapi    |           0.475  |                        0.3343 |                    0.3426 |                         0.3013 |                                    0.3478 |
| qdrant     |           0.3681 |                        0.4217 |                    0.425  |                         0.396  |                                    0.3444 |
| cross-repo |           0.0143 |                        0.0833 |                    0.0833 |                         0.0861 |                                    0.0444 |
