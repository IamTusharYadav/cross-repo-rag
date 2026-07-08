# Retrieval Layer Ablation Benchmark Report
Generated on: 2026-07-09

Embedding model: `flax-sentence-embeddings/st-codesearch-distilroberta-base` | Collection: `cross_repo_rag_codesearch`

Dataset: `eval/dataset_v3.json` (30 questions). Retrieval-only
metrics (no LLM generation). File-level strict matching against golden files.

## Aggregated Pipeline Performance Comparison
| Metric Layer       |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-------------------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| Strict MRR         |         0.34039  |                      0.303789 |                  0.268387 |                                 0.28302   |
| Repository Recall  |         0.866667 |                      0.95     |                  0.95     |                                 0.966667  |
| Strict Recall@1    |         0.2      |                      0.166667 |                  0.133333 |                                 0.0888889 |
| Optional Recall@1  |         0.111111 |                      0.119444 |                  0.111111 |                                 0.0888889 |
| Weighted Recall@1  |         0.167705 |                      0.148576 |                  0.12069  |                                 0.0952305 |
| Strict Recall@3    |         0.283333 |                      0.227778 |                  0.211111 |                                 0.288889  |
| Optional Recall@3  |         0.169444 |                      0.178889 |                  0.187222 |                                 0.172222  |
| Weighted Recall@3  |         0.245727 |                      0.214349 |                  0.206313 |                                 0.231403  |
| Strict Recall@5    |         0.344444 |                      0.327778 |                  0.327778 |                                 0.4       |
| Optional Recall@5  |         0.205556 |                      0.270556 |                  0.270556 |                                 0.220556  |
| Weighted Recall@5  |         0.292055 |                      0.31048  |                  0.31048  |                                 0.333522  |
| Strict Recall@10   |         0.511111 |                      0.483333 |                  0.483333 |                                 0.561111  |
| Optional Recall@10 |         0.275    |                      0.34     |                  0.356667 |                                 0.278889  |
| Weighted Recall@10 |         0.417858 |                      0.426038 |                  0.432288 |                                 0.457083  |
| P95 Latency (ms)   |        68.7641   |                     63.2436   |                171.845    |                              8601.63      |

## Strict MRR by Question Category
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-----------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| fastapi    |           0.3607 |                        0.2924 |                    0.291  |                                    0.2979 |
| qdrant     |           0.4244 |                        0.416  |                    0.3663 |                                    0.3167 |
| cross-repo |           0.236  |                        0.2029 |                    0.1478 |                                    0.2345 |
