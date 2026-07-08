# Retrieval Layer Ablation Benchmark Report
Generated on: 2026-07-08

Dataset: `eval/dataset_v3.json` (30 questions). Retrieval-only
metrics (no LLM generation). File-level strict matching against golden files.

## Aggregated Pipeline Performance Comparison
| Metric Layer       |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-------------------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| Strict MRR         |        0.397381  |                     0.356197  |                 0.35941   |                                 0.240692  |
| Repository Recall  |        0.883333  |                     0.983333  |                 0.983333  |                                 0.983333  |
| Strict Recall@1    |        0.3       |                     0.216667  |                 0.216667  |                                 0.111111  |
| Optional Recall@1  |        0.0333333 |                     0.0611111 |                 0.0777778 |                                 0.0777778 |
| Weighted Recall@1  |        0.188027  |                     0.150747  |                 0.156997  |                                 0.09123   |
| Strict Recall@3    |        0.394444  |                     0.361111  |                 0.361111  |                                 0.194444  |
| Optional Recall@3  |        0.102778  |                     0.134444  |                 0.134444  |                                 0.137222  |
| Weighted Recall@3  |        0.2822    |                     0.266584  |                 0.266584  |                                 0.164847  |
| Strict Recall@5    |        0.427778  |                     0.411111  |                 0.411111  |                                 0.244444  |
| Optional Recall@5  |        0.136111  |                     0.167778  |                 0.167778  |                                 0.153889  |
| Weighted Recall@5  |        0.315534  |                     0.319894  |                 0.319894  |                                 0.203424  |
| Strict Recall@10   |        0.488889  |                     0.455556  |                 0.455556  |                                 0.472222  |
| Optional Recall@10 |        0.169444  |                     0.237222  |                 0.237222  |                                 0.206667  |
| Weighted Recall@10 |        0.36478   |                     0.374677  |                 0.374677  |                                 0.374675  |
| P95 Latency (ms)   |      127.134     |                    89.9559    |               270.181     |                              8353.35      |

## Strict MRR by Question Category
| Category   |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + Repo Expansion |   Hybrid + Repo Expansion + Cross-Encoder |
|:-----------|-----------------:|------------------------------:|--------------------------:|------------------------------------------:|
| fastapi    |           0.6767 |                        0.542  |                    0.4944 |                                    0.3441 |
| qdrant     |           0.3446 |                        0.3783 |                    0.4286 |                                    0.1757 |
| cross-repo |           0.1708 |                        0.1483 |                    0.1553 |                                    0.2023 |
