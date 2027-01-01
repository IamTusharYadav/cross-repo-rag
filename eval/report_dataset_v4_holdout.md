# Retrieval Layer Ablation Benchmark Report
Generated on: 2026-07-09

Embedding model: `flax-sentence-embeddings/st-codesearch-distilroberta-base` | Collection: `cross_repo_rag_codesearch`

Dataset: `eval/dataset_v4_holdout.json` (8 questions). Retrieval-only
metrics (no LLM generation). File-level exact matching against golden files;
retrieved chunks are deduped to unique files before scoring.

- **Strict MRR** — reciprocal rank of the first golden file.
- **Complete MRR** — reciprocal rank at which *all* golden files appear (0 if any
  is missing); for cross-repo questions this requires both repositories.

## Aggregated Pipeline Performance Comparison
| Metric Layer             |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + All-Repos Expansion |   Hybrid + Repo Expansion + Cross-Encoder |   Dense + Query Decomposition |
|:-------------------------|-----------------:|------------------------------:|--------------------------:|-------------------------------:|------------------------------------------:|------------------------------:|
| Strict MRR               |         0.541667 |                      0.449405 |                  0.449405 |                       0.423769 |                                  0.577083 |                      0.283234 |
| Complete MRR (all files) |         0.520833 |                      0.431548 |                  0.431548 |                       0.412405 |                                  0.545833 |                      0.274306 |
| Repository Recall        |         1        |                      1        |                  1        |                       1        |                                  1        |                      1        |
| Strict Recall@1          |         0.375    |                      0.25     |                  0.25     |                       0.25     |                                  0.375    |                      0.125    |
| Optional Recall@1        |         0.125    |                      0.125    |                  0        |                       0.125    |                                  0        |                      0        |
| Weighted Recall@1        |         0.299279 |                      0.203125 |                  0.174279 |                       0.203125 |                                  0.270433 |                      0.078125 |
| Strict Recall@3          |         0.75     |                      0.5      |                  0.5      |                       0.5      |                                  0.75     |                      0.5      |
| Optional Recall@3        |         0.3125   |                      0.1875   |                  0.1875   |                       0.1875   |                                  0.125    |                      0.1875   |
| Weighted Recall@3        |         0.621995 |                      0.41887  |                  0.41887  |                       0.41887  |                                  0.578726 |                      0.400841 |
| Strict Recall@5          |         0.75     |                      0.5      |                  0.5      |                       0.5      |                                  0.9375   |                      0.5      |
| Optional Recall@5        |         0.3125   |                      0.3125   |                  0.3125   |                       0.1875   |                                  0.25     |                      0.4375   |
| Weighted Recall@5        |         0.621995 |                      0.447716 |                  0.447716 |                       0.41887  |                                  0.751803 |                      0.458534 |
| Strict Recall@10         |         0.8125   |                      0.9375   |                  0.9375   |                       0.625    |                                  0.9375   |                      0.625    |
| Optional Recall@10       |         0.375    |                      0.375    |                  0.375    |                       0.3125   |                                  0.375    |                      0.5      |
| Weighted Recall@10       |         0.684495 |                      0.780649 |                  0.780649 |                       0.54387  |                                  0.780649 |                      0.569111 |
| P95 Latency (ms)         |       160.099    |                     77.4642   |                219.083    |                     231.429    |                              12514.8      |                   2677.92     |

## Strict MRR by Question Category
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + All-Repos Expansion |   Hybrid + Repo Expansion + Cross-Encoder |   Dense + Query Decomposition |
|:-----------|-----------------:|------------------------------:|--------------------------:|-------------------------------:|------------------------------------------:|------------------------------:|
| fastapi    |           0.6667 |                        0.4524 |                    0.4524 |                         0.4271 |                                    0.5083 |                        0.5    |
| qdrant     |           0.5    |                        0.5476 |                    0.5476 |                         0.5303 |                                    0.7778 |                        0.0648 |
| cross-repo |           0.1667 |                        0.1429 |                    0.1429 |                         0.0909 |                                    0.25   |                        0.0714 |

## Complete MRR by Question Category (all golden files retrieved)
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + All-Repos Expansion |   Hybrid + Repo Expansion + Cross-Encoder |   Dense + Query Decomposition |
|:-----------|-----------------:|------------------------------:|--------------------------:|-------------------------------:|------------------------------------------:|------------------------------:|
| fastapi    |           0.6667 |                        0.4524 |                    0.4524 |                         0.4271 |                                    0.5083 |                        0.5    |
| qdrant     |           0.5    |                        0.5476 |                    0.5476 |                         0.5303 |                                    0.7778 |                        0.0648 |
| cross-repo |           0      |                        0      |                    0      |                         0      |                                    0      |                        0      |
