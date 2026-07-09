# Retrieval Layer Ablation Benchmark Report
Generated on: 2026-07-09

Embedding model: `flax-sentence-embeddings/st-codesearch-distilroberta-base` | Collection: `cross_repo_rag_codesearch`

Dataset: `eval/dataset_v4.json` (30 questions). Retrieval-only
metrics (no LLM generation). File-level exact matching against golden files;
retrieved chunks are deduped to unique files before scoring.

- **Strict MRR** — reciprocal rank of the first golden file.
- **Complete MRR** — reciprocal rank at which *all* golden files appear (0 if any
  is missing); for cross-repo questions this requires both repositories.

## Aggregated Pipeline Performance Comparison
| Metric Layer             |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-------------------------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| Strict MRR               |         0.451178 |                      0.437302 |                  0.403413 |                                  0.367222 |
| Complete MRR (all files) |         0.28578  |                      0.269762 |                  0.25254  |                                  0.225185 |
| Repository Recall        |         0.916667 |                      0.983333 |                  0.983333 |                                  0.983333 |
| Strict Recall@1          |         0.233333 |                      0.25     |                  0.2      |                                  0.133333 |
| Optional Recall@1        |         0.127778 |                      0.1      |                  0.122222 |                                  0.111111 |
| Weighted Recall@1        |         0.196711 |                      0.197089 |                  0.169737 |                                  0.122807 |
| Strict Recall@3          |         0.5      |                      0.35     |                  0.35     |                                  0.4      |
| Optional Recall@3        |         0.222222 |                      0.255556 |                  0.255556 |                                  0.238889 |
| Weighted Recall@3        |         0.408966 |                      0.318052 |                  0.318052 |                                  0.345598 |
| Strict Recall@5          |         0.533333 |                      0.55     |                  0.583333 |                                  0.516667 |
| Optional Recall@5        |         0.338889 |                      0.327778 |                  0.327778 |                                  0.338889 |
| Weighted Recall@5        |         0.468402 |                      0.477725 |                  0.498558 |                                  0.462743 |
| Strict Recall@10         |         0.65     |                      0.683333 |                  0.683333 |                                  0.683333 |
| Optional Recall@10       |         0.444444 |                      0.422222 |                  0.422222 |                                  0.405556 |
| Weighted Recall@10       |         0.585498 |                      0.594871 |                  0.594871 |                                  0.588621 |
| P95 Latency (ms)         |        70.7381   |                     61.2229   |                180.565    |                              12687.2      |

## Strict MRR by Question Category
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-----------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| fastapi    |           0.475  |                        0.3343 |                    0.3376 |                                    0.3478 |
| qdrant     |           0.4361 |                        0.605  |                    0.5    |                                    0.4228 |
| cross-repo |           0.4424 |                        0.3726 |                    0.3726 |                                    0.3311 |

## Complete MRR by Question Category (all golden files retrieved)
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-----------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| fastapi    |           0.475  |                        0.3343 |                    0.3376 |                                    0.3478 |
| qdrant     |           0.3681 |                        0.475  |                    0.42   |                                    0.3278 |
| cross-repo |           0.0143 |                        0      |                    0      |                                    0      |
