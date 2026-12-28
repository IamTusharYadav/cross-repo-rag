# Architecture Decisions Log
This document records the architectural decisions, trade-offs, and evidence behind the ingestion, retrieval, and evaluation layers of the Cross-Repo RAG system.

---

## 1. Local Cache Invalidation Topology: Relational State Ledger via SQLite

* **Context**: Parsing and embedding large repositories (`fastapi`, `qdrant-client`) on every run introduces unnecessary compute cost and vector collection drift.
* **Options Considered**:
  1. **Stateless Full Re-Indexing** - simple, but doesn't scale.
  2. **In-Vector Payload Inspections** - checking Qdrant at runtime for existing paths; expensive network round-trips, can't reliably detect in-place content edits.
  3. **Out-of-Band State Tracking Ledger (SQLite)** - track file state locally in a relational schema.
* **Decision**: Option 3.
* **Justification**: Implemented via `src.db.state_manager.IngestionStateManager`. The `needs_processing()` method gives O(1) local signature lookups, bounding embedding work strictly to new or modified files.

---

## 2. Vector Key Strategy: Deterministic Namespace-Driven UUID5

* **Context**: Vector stores need unique point IDs. Random IDs (UUID4) turn re-runs into permanent duplicate insertions instead of updates.
* **Options Considered**:
  1. **Auto-incrementing integer sequences** - breaks under multi-process writes across repos.
  2. **Random UUID4** - bloats the index on every re-run.
  3. **Deterministic UUID5** derived from a stable chunk identity string.
* **Decision**: Option 3.
* **Justification**: `uuid.uuid5(uuid.NAMESPACE_DNS, semantic_chunk_id)`. Re-running ingestion updates the same point slot instead of duplicating it - this is what makes the SQLite ledger in Decision 1 actually safe to combine with re-indexing.

---

## 3. Chunk Tracking Integrity: Structural Signature vs. Stable Semantic Address

* **Context**: Line numbers shift as code changes; a purely line-based or hash-based ID cascades into broken identities across a file after any edit.
* **Decision**: Track both identifiers as parallel metadata:
  * **`chunk_id`** (SHA-256 of literal text) - detects whether content has physically changed.
  * **`semantic_chunk_id`** (`{repo}::{symbol_path}::chunk{idx}`) - a stable logical coordinate independent of line drift, used as the UUID5 source for Decision 2.

---

## 4. Operational Resilience: Post-File Drift Pruning & Atomic State Processing

* **Context**: Edited or shrunk files leave orphaned vectors behind if old chunks aren't cleaned up; deleted files leave orphaned vectors indefinitely.
* **Design**:
  * **Atomicity**: `src/ingest.py` follows chunk → redact → embed → upsert → prune, in that order. The file is only marked processed in SQLite after every stage succeeds, so a failure mid-pipeline is retried cleanly on the next run rather than leaving a half-written state.
  * **Drift pruning**: `VectorStoreManager.prune_file_chunks()` deletes any vector tied to a file but absent from the current run's active-ID set.
  * **Orphan reconciliation**: a separate pass compares the SQLite ledger against the filesystem and removes vectors/records for files that no longer exist on disk.

---

## 5. Benchmark Redesign: From Regression Questions to a Representative Developer Benchmark

* **Context**: The original evaluation set was a small number of manually written regression-style questions - useful for smoke-testing, but too small to support statistically meaningful comparisons between retrieval configurations.
* **Decision**: Replace it with a 30-question benchmark, split across three categories - FastAPI-only, Qdrant-only, and cross-repository integration - phrased as natural developer questions rather than filename lookups, so the benchmark exercises semantic retrieval rather than string matching.
* **Consequence**: this became the fixed evaluation set for every retrieval-layer ablation described below (Decisions 6, 8, 9). Any future reranker or retrieval tuning should be checked against a held-out split of this set, not the full set, to avoid tuning decisions against the same questions used to measure them.

---

## 6. Evidence-Driven Bottleneck Diagnosis: Candidate Generation Before Reranking

* **Context**: With AST-aware reranking in place, Recall@10 on the 30-question benchmark still sat below 30% (see *Benchmark A* in Benchmark Results below) - i.e., relevant files were frequently missing from the candidate pool entirely, not merely mis-ranked within it.
* **Options Considered**:
  1. Keep tuning reranker heuristics.
  2. Add filename-specific boosting for known targets (see Decision 7 - rejected).
  3. Run a systematic evaluation to isolate whether the bottleneck was candidate generation or reranking.
* **Decision**: Option 3.
* **Finding**: correct files were frequently absent from the top-10 candidates before reranking ever ran (confirmed via deep-pool debugging in `eval_true_rank.py`, which found target files absent up to a search depth of 150). No amount of reranker tuning can recover a document that was never retrieved. This redirected effort toward candidate generation - hybrid dense + sparse retrieval (Decision 8) and repository-aware expansion (Decision 9).

---

## 7. Rejected Alternative: Filename-Specific Boosting

* **Context**: Following the diagnosis in Decision 6, one quick fix would have been to hardcode score boosts for filenames known to be benchmark targets (e.g. `qdrant_client.py`).
* **Decision**: Rejected.
* **Justification**: this would inflate benchmark metrics without improving the underlying retrieval model, and would couple the system to the naming conventions of these two specific repositories - breaking generalization to any other codebase pair a user might index.

---

## 8. Hybrid Candidate Generation: Dense + Sparse (BM25) + RRF

* **Context**: Dense retrieval alone favored explanatory documentation over implementation code, and missed files identifiable mainly by exact lexical signals - API names, filenames, class names - that don't embed distinctively.
* **Options Considered**:
  1. Dense-only (status quo).
  2. Increase dense `top_k` depth.
  3. Add a parallel sparse (BM25) lexical pathway, merged with dense via Reciprocal Rank Fusion.
* **Decision**: Option 3.
* **Implementation**: dense (BGE embeddings) and sparse (BM25) queries run in parallel; results are merged via Qdrant's native RRF.
* **Result**: see *Benchmark B* in Benchmark Results below (Hybrid baseline column) - improves candidate diversity and lexical matching for identifiers/filenames over the dense-only baseline in *Benchmark A*, without changing downstream reranking logic.

---

## 9. Repository-Aware Candidate Expansion

* **Context**: Cross-repository questions need evidence from both repos, but a single global hybrid query tends to concentrate candidates in whichever repository scores higher on average, starving the other.
* **Options Considered**:
  1. Increase global retrieval depth.
  2. Manually expand against a fixed repo list.
  3. Dynamically detect which repositories are represented in the initial candidate pool, then run a targeted second hybrid pass scoped to each.
* **Decision**: Option 3.
* **Implementation**: after the initial hybrid pass, active repositories are inferred from the returned payloads; a second hybrid query is run per detected repo and merged with the first pass, deduplicated by point ID.
* **Result**: see *Benchmark B*, "Hybrid + Repo Expansion + AST" column - the largest single improvement measured so far (Recall@10 0.33 → 0.50, MRR 0.28 → 0.34), at the cost of ~35% higher P95 latency from the extra scoped queries.


---
 
## 10. Neural Cross-Encoder Reranker: `BAAI/bge-reranker-base`
 
* **Context**: The heuristic `ASTAwareReranker` (Decision 9's rerank step) adjusts scores via path penalties, symbol-token matching, and call-graph bonuses - a legitimate but hand-tuned technique with no learned semantic understanding of the query/chunk relationship.
* **Decision**: Add a `diversified_cross` pipeline mode that scores the deduplicated, repo-expanded candidate pool with a real cross-encoder (`CrossEncoder("BAAI/bge-reranker-base")`, loaded once in `__init__`, called via `.predict()` over `[query, chunk_text]` pairs) instead of the heuristic reranker, evaluated as its own column rather than replacing the heuristic mode.
* **Result**: see *Benchmark C* below - Recall@10 improves to 0.483 (the highest recorded), but MRR (0.185) and Recall@1 (0.067) are the worst of any configuration measured, and P95 latency is 12,361 ms.
* **Latency assessment**: the cross-encoder is instantiated once, not per-query, so this is not a model-reload bug. The likely cause is unbatched, untruncated `CrossEncoder.predict()` calls over a wide candidate pool (up to `PRIMARY_POOL_LIMIT` + `EXPANSION_POOL_LIMIT` × detected repos, i.e. potentially 35–50 pairs per query) with each pair's chunk text going in at full length. This is a real, expected cost of cross-attention reranking at this pool size and precision, not a defect - but 12s is unusable for interactive use and needs addressing before this mode is production-viable: cap the pool fed to the cross-encoder, set `max_length` on `predict()`, and/or move inference to GPU.
* **Ranking-quality assessment**: still open - see Decision 12. Recall@10 rising while MRR and Recall@1 fall is not automatically evidence the cross-encoder is wrong; it may be scoring pool members it wasn't given before (post-expansion) that the heuristic reranker never saw. This needs to be separated from the open dense/hybrid discrepancies below before drawing a conclusion either way.

---

## 11. Retrieval Benchmark Freeze Decision

* **Context**: The retrieval benchmark has evaluated four progressively more sophisticated retrieval pipelines across a manually curated benchmark of 30 software engineering questions.
* **Options Considered**:
  1. Continue active retrieval architecture development and pipeline tuning.
  2. Freeze retrieval architecture development at the current baseline to focus on the remaining RAG system components.
* **Decision**: Option 2. Freeze retrieval architecture development after completing the current retrieval benchmark and continue development with the existing retrieval stack.
* **Justification**: At this stage, additional retrieval experimentation is expected to provide diminishing returns compared to completing the remaining components of the RAG system. Future retrieval improvements will be tracked as Version 2 work.
* **Findings**: The benchmarking process successfully identified:
  * Strengths and weaknesses of each retrieval strategy.
  * Recurring retrieval failure patterns.
  * Benchmark dataset limitations.
  * Future retrieval improvements.
* **Key Observations**:
  * Dense retrieval achieved the highest overall MRR and Recall@1.
  * Hybrid retrieval substantially improved repository coverage.
  * AST chunking produced the strongest Recall@10 while maintaining competitive ranking quality.
  * Cross-Encoder reranking increased retrieval latency by two orders of magnitude while reducing overall ranking metrics on the benchmark.
  * Repository recall reached approximately 98% for all hybrid-based pipelines, indicating repository-level retrieval is largely solved.

---

## 12. Embedding Model A/B (V2): Code-Specific Beats General-Purpose

* **Context**: Decision 11 froze the retrieval *architecture* but flagged embedding quality as V2 work. The dense model was general-purpose `bge-base-en-v1.5`; the corpus is code.
* **Method**: ingest each candidate into its own collection (`cross_repo_rag_<model>`) and run the identical ablation back-to-back, so the only variable is the embedding model. Added `TRUST_REMOTE_CODE` and `DENSE_MAX_SEQ_LENGTH` settings so a candidate is swappable by env alone.
* **Rejected - failed the CPU-deployment constraint, not accuracy**:
  * `jinaai/jina-embeddings-v2-base-code` - its `trust_remote_code` module is incompatible with the installed `transformers` (ImportError).
  * `Alibaba-NLP/gte-modernbert-base` - loads, but ~2–3 s/chunk on CPU (ModernBERT loses its speed edge without GPU/flash-attention) → hours to ingest and seconds per query. Disqualified before eval; a model you can't serve is not a candidate.
* **Decision**: ship `flax-sentence-embeddings/st-codesearch-distilroberta-base` - code-search trained, distilled (so it's *faster*, not slower), no remote code. Run at `max_seq_length=512` (native default 128) so it sees full chunks and matches the indexed vectors.
* **Result (Benchmark F, back-to-back, identical corpus/eval)**: on the Dense config, Strict MRR **0.285 → 0.340 (+19%)**, cross-repo MRR **0.15 → 0.24 (+57%)**, Recall@1 0.15 → 0.20, P95 **93 → 69 ms**. Trade-off: Recall@5/@10 fell ~5–9% - it ranks the right file higher but casts a shallower net; acceptable for feeding top-k to an LLM.
* **Consequence - production config change**: with the stronger embedder, plain **Dense** now wins Strict MRR and every category split and is the fastest config, so it replaces "Hybrid + Repo Expansion" as the shipped default (**this supersedes the Benchmark E production choice below**). Hybrid still buys higher Repository Recall (0.95 vs 0.87) and remains a one-line switch if repo coverage is valued over ranking. bge is kept as a commented one-line revert in `config.py`. *(Production was later switched back to Hybrid + Repo Expansion once the cross-repo dataset was corrected - see Decision 15; Dense and Hybrid tie on overall MRR, and Hybrid wins the cross-repo capability that is the project's point.)*

---

## 13. Golden-Dataset Audit & Eval-Metric Correction (v4)

* **Context**: before trusting the embedder A/B, the golden set (`dataset_v3`) and the metric code were audited by tracing every question to source. Several problems were *deflating* scores and mis-measuring the headline capability.
* **Dataset defects fixed (→ `dataset_v4.json`)**:
  * **Mislabeled goldens** (retriever found the right file, scored a miss): Q17 "collections deleted" pointed at `local_collection.py` (which deletes *points*) instead of `qdrant_client.py::delete_collection`; Q14 "vector search" and Q15 "payload filters" pointed at the local backend / README instead of the user-facing API / `local/payload_filters.py`. Relabeled to the file that actually answers each question.
  * **Broken path**: Q10 optional `fastapi/middleware.py` doesn't exist (it's a package) → `fastapi/middleware/__init__.py`.
  * **Cross-repo redundancy**: 7 of 10 cross-repo questions shared just 2 golden pairs; replaced with 10 **distinct** pairs so the differentiator isn't measured on 2 files.
* **Eval-logic defects fixed (`_calculate_metrics`)**:
  * Recall@k and MRR ran over the per-**chunk** list, so duplicate chunks of one file filled the window and shifted ranks → **dedupe to unique files first**.
  * Substring/`endswith` matching → **exact** normalised-path match (so `qdrant_client.py` ≠ `async_qdrant_client.py`).
  * Repository Recall used a hardcoded `[:20]` window → now all retrieved files.
  * "Cross-repo MRR" fired on the *first* golden hit - a cross-repo question could score 1.0 while missing an entire repo. Added **Complete MRR** = reciprocal rank at which *all* golden files appear (0 if any missing); for cross-repo it requires both repos.
* **Held-out set**: added `dataset_v4_holdout.json` (8 new, source-verified questions, never used for tuning) to check overfitting from iterating on the same 30 (the risk Decision 5 warned about).
* **Findings (Benchmark G)**:
  * Corrected metrics *raised* Strict MRR (fixing the deflating mislabels + chunk-rank windows): Dense 0.34 → **0.451**. Dense stays the best config, so the production choice holds.
  * **Complete MRR exposed that cross-repo retrieval is ~half-solved**: cross-repo Complete MRR ≈ **0.01** across all configs - the system reliably finds *one* relevant repo but almost never *both* golden files. Repository Recall (0.98, any file per repo) had masked this.
  * **No overfitting**: on the held-out set Dense Strict MRR is **0.54 ≥ 0.45** on the tuned set (single-repo generalises); cross-repo Complete MRR is 0 on the held-out set too - a genuine capability gap, not a tuning artifact.
* **Open problem (V2)**: cross-repo *completeness*. Candidate levers - a per-repo top-k floor so both repos always reach the final context, query decomposition into per-repo sub-queries, or accepting that neither repo contains real integration code and scoring accordingly.

---

## 14. Cross-Repo Golden Reframing: Usage Docs for Integration Questions

* **Context**: two structural retrieval fixes (Stage 0 ALL_REPOS, Stage 2 DECOMPOSE) both failed to move cross-repo **Complete MRR** off ~0.02, while each improved the strict/recall signals. That divergence pointed at the *dataset*, not the retriever. A per-golden oracle test (hand-written ideal per-repo sub-queries, `eval/oracle_cross_repo.py`) confirmed it: with focused queries **7/10** cross-repo questions become complete, but a hard core stays missing under *any* reasonable query.
* **Root cause**: the cross-repo questions are usage/how-to questions ("How should AsyncQdrantClient be initialized in a FastAPI lifespan?"), but their FastAPI-side goldens were **framework-internal source files** (`applications.py`, `dependencies/utils.py`) - the *machinery that implements* the mechanism, not the file that *answers* the question. Those files don't textually contain the usage the question asks about, so they are unretrievable by construction - a synthetic label, not a retrieval failure.
* **Two hard limits worth stating plainly**:
  1. **Complete MRR for a 2-golden question caps at 0.5** (the earliest both files can be present is ranks 1 and 2 → 1/2). Any target above 0.5 on this metric is unreachable by definition; the honest ceiling is 0.5, realistic is lower.
  2. No retrieval technique can rank a file that doesn't contain the answer as if it does.
* **Decision**: reframe the genuinely-synthetic cross-repo goldens to the file that *actually answers the usage question* - the official FastAPI **doc page** for that mechanism, which every case verified retrievable at **rank #1** with a natural query:
  * **Q021** (lifespan): `applications.py` → `docs/advanced/events.md`
  * **Q030** (dependency injection): `dependencies/utils.py` → `docs/tutorial/dependencies/index.md`
  * **Q027** (streaming upload): `routing.py` → `docs/tutorial/request-files.md` (a quality upgrade - `routing.py` was retrievable, but the request-files tutorial is the genuine how-to)
  The demoted source files stay as `optional_files` (still relevant context). The Qdrant-side goldens are unchanged - they are source files that already retrieve well.
* **Integrity guardrail (mirrors Decision 7)**: goldens were relabeled to the file that genuinely *best answers the question*, verified independently to rank #1 on a plain concept query - **not** reverse-engineered to whatever the retriever happened to return. This is the mirror of Decision 13, which moved *single-repo* "where is X implemented" questions from docs → source: implementation questions want the source file; **usage/integration questions want the usage doc**. The distinction is now the dataset's stated labeling philosophy.
* **Decomposer improvement (paired change)**: the Stage 2 trace showed the LLM emitted generic sub-queries (for Q024 it retrieved `routing.py`/`responses.py`, missing `encoders.py`, which the oracle's `jsonable_encoder` query surfaced at #2). The `QueryDecomposer` prompt was sharpened to name the **specific public API symbol** (real class/function/decorator name) rather than a paraphrase - a domain-agnostic instruction, validated on the held-out set to confirm it generalises rather than overfitting the 30.
* **Result**: see *Stage 3* in Benchmark Results below.

---

## 15. Production Config: Hybrid + Repo Expansion (re-selected after the dataset fix)

* **Context**: Decision 12 shipped plain **Dense** because, on the *then-current* dataset, Dense won Strict MRR and every category split. Decision 14 corrected the synthetic cross-repo goldens, which changed the trade-off: the two configs now **tie on the headline number** but differ in *shape*.
* **Evidence** (`eval/report.md`, relabelled `dataset_v4`, Dense vs Hybrid + Repo Expansion):

  | Metric | Dense | Hybrid + Repo Expansion |
  |:--|--:|--:|
  | Strict MRR (overall) | 0.451 | 0.445 |
  | Complete MRR (overall) | 0.286 | 0.284 |
  | Repository Recall | 0.917 | **0.983** |
  | Strict Recall@10 | 0.650 | **0.717** |
  | **cross-repo Complete MRR** | 0.014 | **0.083** (6×) |
  | qdrant Strict MRR | 0.436 | **0.555** |
  | fastapi Strict MRR | **0.475** | 0.343 |
  | P95 latency | **74 ms** | 220 ms |

* **Decision**: ship **Hybrid + Repo Expansion** (`SearchStrategy.HYBRID` + `ExpansionStrategy.REPOSITORY`, reranker `none`), set in `src/main.py`. **This supersedes Decision 12's Dense default.**
* **Justification**: the two configs are within noise on overall MRR, but Hybrid + Repo Expansion wins the capability this project exists to demonstrate - **Repository Recall 0.98 vs 0.92** (both libraries reliably surfaced), **cross-repo Complete MRR 6× higher**, and deeper Recall@10 - for ~150 ms extra (still well under interactive budget). BM25 fusion also recovers exact-identifier matches dense misses (qdrant Strict 0.555 vs 0.436). The cost is top-1 precision on single-repo FastAPI questions (0.343 vs 0.475); acceptable, because the RAG generator consumes top-k, not top-1, and the cross-repo story is the differentiator. Plain **Dense** remains a one-line revert (`DENSE` / `NONE`) documented in `main.py`.

---

## 18. New Repository Pair: Saleor's Dashboard and Backend

*(16 and 17 cover an experiment that was measured and stopped before release, so they are not in this file.)*

* **Context**: FastAPI and the Qdrant client never mention each other: no imports, no docs pages, no issues. Decision 14 had already traced the poor two-repository results to that. The answers people wanted were in neither repository.
* **Decision**: index one product that lives in two repositories, Saleor's dashboard (TypeScript) and backend (Python). They meet at GraphQL: the dashboard sends `orderCancel`, and the backend maps `order_cancel` to the class `OrderCancel`.
* **How the link is used**: every chunk carries the operations it sends or handles. A small AI call picks at most two operations for the question from those both sides know. The code tied to them comes first, then the functions that code calls, then ordinary hybrid search in each repository. If the AI call fails, search carries on without it.
* **Result**: 7 of 10 two-repository questions got every piece of code they need, against 0 of 10 for Decision 15's setup on the same index. The pass mark of 7 was set beforehand. Details and limits: [the report from that test](https://github.com/IamTusharYadav/cross-repo-rag/blob/cbcf70c/eval/saleor_report.md).
* **What did not work**: following links only from search hits passed 1 of 6 practice questions, because plain words rarely surfaced the right code to start from. Picking the operation first passed 5 of 6.
* **Fixed on the way**: class chunks held only the `class` line, so fields and permissions were never searchable; and chunk ids used the file's name without its folder, so same-named files overwrote each other.
* **Trade-off**: about half a second and a fraction of a cent more per question, and only orders, products, stock and payments are covered.

---

## 19. Answers That State Their Conditions, and Guardrails

* **Context**: the first Saleor test checked only which code was found. Graded against facts written from the source, the answers stated 27/45 on 16 practice questions and left out half of the conditions, even when the AI had all the code.
* **Search**: it now also follows parent classes, checks on objects (`order.can_cancel()`), background jobs (`task.delay()`), the parts a page shows, and what called functions call. The prompt limit went from 4,000 to 6,000 tokens; 7,000 and more did not help. All of this reads the existing index.
* **Answer**: the model first lists every condition in the code, then answers. Practice went to 41/45; 14 unseen questions gave 33/37.
* **Guardrails**: the call that picks operations also says whether the question is about the shop, so turning away the rest costs nothing extra. If that call fails or is unsure, the question goes through: refusing a real question is worse, and the answering model declines too. Names in code style that aren't in the code the AI read add a visible warning.
* **Trade-off**: more reading per answer, so each one costs and takes a little more. Measured on the live site on 28 December 2026: about 7 seconds (median of 14 new questions, 5 to 12) and $0.0016 (average of 6).
* **Corrected**: T8 in the first test could never pass, because its marker didn't match the stored text. Details: `eval/saleor_report.md`.

---

## Benchmark Results

All runs use the 30-question benchmark from Decision 5.

### Benchmark A - Dense-Only (pre-hybrid baseline, generated 2026-06-25)

| Metric | Dense Baseline | Dense + AST Rerank | Dense + Repo Expansion + AST |
|:---|---:|---:|---:|
| MRR | 0.199 | 0.270 | 0.281 |
| Recall@1 | 0.150 | 0.233 | 0.250 |
| Recall@3 | 0.217 | 0.233 | 0.267 |
| Recall@5 | 0.233 | 0.233 | 0.267 |
| Recall@10 | 0.233 | 0.233 | 0.267 |
| P95 Latency (ms) | 116.0 | 82.9 | 206.1 |

This is the run referenced in Decision 6 - Recall@10 plateaus at 0.267 even with reranking and repo expansion layered on top of dense-only candidate generation, which is what pointed at candidate generation (not reranking) as the bottleneck.

### Benchmark B - Hybrid Retrieval (generated 2026-07-01)

| Metric | Hybrid (Dense + BM25 + RRF) Baseline | Hybrid + AST Rerank | Hybrid + Repo Expansion + AST |
|:---|---:|---:|---:|
| MRR | 0.221 | 0.281 | 0.335 |
| Recall@1 | 0.133 | 0.217 | 0.233 |
| Recall@3 | 0.217 | 0.217 | 0.250 |
| Recall@5 | 0.250 | 0.283 | 0.333 |
| Recall@10 | 0.333 | 0.450 | 0.500 |
| P95 Latency (ms) | 164.5 | 119.2 | 221.0 |

**Reading these honestly**: switching to hybrid candidate generation (Decision 8) lifted the Recall@10 ceiling from 0.267 to 0.333 before any reranking. Repo-aware expansion (Decision 9) then pushed it to 0.500 - the single biggest lever measured so far. But even in the best configuration, half of the golden-answer files still never appear in the top 10. That's still a candidate-generation limitation, not a reranking one, and it's the reason Decision 10 (named multi-vector storage) and a real cross-encoder reranker are the next priorities, ahead of any further heuristic tuning.

### Benchmark C - Cross-Encoder Trial (2026-07-01)
 
| Metric | Dense Baseline | Hybrid (Dense + BM25 + RRF) | Hybrid + AST | Hybrid + Repo Expansion + Cross-Encoder |
|:---|---:|---:|---:|---:|
| MRR | 0.278 | 0.239 | 0.281 | 0.185 |
| Recall@1 | 0.217 | 0.150 | 0.217 | 0.067 |
| Recall@3 | 0.317 | 0.217 | 0.217 | 0.183 |
| Recall@5 | 0.317 | 0.283 | 0.283 | 0.217 |
| Recall@10 | 0.367 | 0.333 | 0.450 | 0.483 |
| P95 Latency (ms) | 113.0 | 120.3 | 100.3 | 12,361.7 |
 
Column-by-column status: the final column's high latency is explained (Decision 10 - unbatched cross-attention over a wide pool, not a reload bug) but its ranking-quality result is not yet interpretable on its own, because the **Dense Baseline** and **Hybrid** columns in this same run don't reconcile with Benchmarks A/B.


### Benchmark D - Retrieval Stack Freeze (2026-06-02)

| Metric Layer       |   Dense Baseline |   Hybrid (Dense + BM25 + RRF) |   Hybrid + AST |   Hybrid + Repo Expansion + Cross-Encoder |
|:-------------------|-----------------:|------------------------------:|---------------:|------------------------------------------:|
| Strict MRR         |        0.31085   |                     0.26818   |      0.294387  |                                 0.196886  |
| Repository Recall  |        0.883333  |                     0.983333  |      0.983333  |                                 0.983333  |
| Strict Recall@1    |        0.25      |                     0.183333  |      0.216667  |                                 0.0666667 |
| Optional Recall@1  |        0.0833333 |                     0.0944444 |      0.0944444 |                                 0.113889  |
| Weighted Recall@1  |        0.176113  |                     0.142999  |      0.160543  |                                 0.0817603 |
| Strict Recall@3    |        0.35      |                     0.25      |      0.25      |                                 0.25      |
| Optional Recall@3  |        0.152778  |                     0.202778  |      0.177778  |                                 0.155556  |
| Weighted Recall@3  |        0.26869   |                     0.222002  |      0.212627  |                                 0.206467  |
| Strict Recall@5    |        0.35      |                     0.283333  |      0.316667  |                                 0.283333  |
| Optional Recall@5  |        0.186111  |                     0.217778  |      0.211111  |                                 0.188889  |
| Weighted Recall@5  |        0.28119   |                     0.250237  |      0.273021  |                                 0.244608  |
| Strict Recall@10   |        0.4       |                     0.366667  |      0.45      |                                 0.416667  |
| Optional Recall@10 |        0.219444  |                     0.270556  |      0.278889  |                                 0.238889  |
| Weighted Recall@10 |        0.320336  |                     0.324727  |      0.375331  |                                 0.338798  |

---

### Benchmark E - Post-fix re-freeze (2026-07-08)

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

Benchmark D was measured **before** two retrieval-layer bugs were fixed, so its
numbers were re-frozen after the fixes. Live results in `eval/report.md`; this
entry records what changed and why.

**Bugs fixed before this run**
1. *Repository filter was silently ignored.* `search_by_repo` passed
   `filter=` to `query_points`, which accepts `**kwargs` and swallowed the wrong
   name - repo-scoped expansion ran **unfiltered**. Fixed to `query_filter=` plus
   a `filter=` inside each `Prefetch`. Verified live: a cross-repo query now
   returns context from both repositories, and Repository Recall rises from
   0.88 (dense) to **0.98** on every hybrid config.
2. *Reranker mixed three incompatible score scales* (RRF ~0.02 + 0.15/path-token
   + raw cross-encoder logits, blended 0.3/0.7). Rewritten so the cross-encoder
   logit is the **sole** final sort key over a capped pool; the path/symbol
   keyword bonus is demoted to a pure tiebreaker (identifier tokens only).

**Clean incremental ablation (each column adds one component):**

| Config | Strict MRR | Repo Recall | Recall@10 | P95 (ms) | cross-repo MRR |
|:--|--:|--:|--:|--:|--:|
| Dense | 0.397 | 0.883 | 0.489 | 127 | 0.171 |
| Hybrid (Dense+BM25+RRF) | 0.356 | 0.983 | 0.456 | 90 | 0.148 |
| Hybrid + Repo Expansion | 0.359 | 0.983 | 0.456 | 270 | 0.155 |
| + Cross-Encoder | 0.241 | 0.983 | 0.472 | **8353** | 0.202 |

**Decision: the cross-encoder is NOT shipped.** With the score-scale bug fixed
and CE logits as the sole authority, the cross-encoder still *lowers* strict MRR
(0.36 → 0.24), halves Recall@1, and costs ~8s P95 - because `bge-reranker-base`
is a general NL reranker that prefers prose/tutorial chunks that echo the query
wording over the golden implementation file. It does help the cross-repo split
(0.16 → 0.20), but not enough to justify the latency or the single-repo
regression. `settings.RERANKER_STRATEGY` defaults to `none`, and the API no
longer loads the model at startup (RAM/startup win). Re-enabling is a one-line
env change if a code-tuned reranker replaces it.

**Production config: `Hybrid + Repo Expansion`, no reranker.** *(Superseded by
Decision 12 / Benchmark F - after the embedding A/B, plain Dense on the
code-specific model became the shipped config.)* At the time, it maximised
Repository Recall (0.98 - both libraries reliably surfaced), stayed fast (270ms
P95), and expansion lifted the qdrant and cross-repo MRR splits. The bge Dense
column had a higher raw MRR but missed an entire repository 12% of the time,
which is why hybrid was preferred *until a stronger embedder narrowed that gap*.

---

### Benchmark F - Embedding A/B: code-specific vs bge (2026-07-09)

Same corpus, chunker, and eval as the live `eval/report.md`; the only variable is
the dense embedding model. Each model runs on its own collection, back-to-back.

| Config | Model | Strict MRR | Repo Recall | Recall@10 | cross-repo MRR | P95 (ms) |
|:--|:--|--:|--:|--:|--:|--:|
| Dense | bge-base-en-v1.5 | 0.285 | 0.900 | 0.539 | 0.150 | 93 |
| **Dense** ⭐ | **st-codesearch-distilroberta** | **0.340** | 0.867 | 0.511 | **0.236** | **69** |

The code-specific model wins Strict MRR (+19%), cross-repo MRR (+57%), and
Recall@1, and is faster (distilled). It gives up a little deep recall
(Recall@5/@10) and Repository Recall (0.90 → 0.87). Full 4-config table and live
numbers: `eval/report.md`. bge remains a one-line revert in `config.py`.

### Benchmark G - v4 dataset + corrected metrics (2026-07-09)

`dataset_v4.json`, codesearch model, file-level **exact** matching with chunks
deduped to unique files (see Decision 13). Strict MRR = first golden file;
Complete MRR = rank at which *all* golden files appear.

| Config | Strict MRR | Complete MRR | Repo Recall | Recall@10 | P95 (ms) |
|:--|--:|--:|--:|--:|--:|
| **Dense** ⭐ | **0.451** | **0.286** | 0.917 | 0.650 | 71 |
| Hybrid (Dense+BM25+RRF) | 0.437 | 0.270 | 0.983 | 0.683 | 61 |
| Hybrid + Repo Expansion | 0.403 | 0.253 | 0.983 | 0.683 | 181 |
| + Cross-Encoder | 0.367 | 0.225 | 0.983 | 0.683 | 12687 |

Strict MRR by category (Dense): fastapi 0.475, qdrant 0.436, cross-repo 0.442.
**Complete MRR by category (Dense): fastapi 0.475, qdrant 0.368, cross-repo 0.014**
- the headline finding: cross-repo questions rarely retrieve *both* golden files.
Held-out set (`dataset_v4_holdout.json`, 8 Qs): Dense Strict MRR 0.54 (≥ tuned
0.45) → single-repo retrieval generalises; cross-repo Complete MRR is 0 there too.

### Stage 0 - All-Repos expansion for cross-repo completeness (negative result)

* **Hypothesis**: the existing repo-expansion only re-queries repos already in the primary pool and bails when fewer than two are present, so a cross-repo query dominated by one repo never fetches the other. `ExpansionStrategy.ALL_REPOS` instead queries *every* indexed repo (`settings.INDEXED_REPOS`) and merges by fusion score - a zero-LLM structural fix.
* **Result**: Repository Recall rose 0.98 → **1.0** (both repos now always present), but cross-repo **Complete MRR stayed ~0.01** - no improvement - and it *hurt* single-repo (fastapi Strict MRR 0.34 → 0.30, Strict Recall@5 0.58 → 0.43) at 2.6× latency. **Not shipped; kept as a documented ablation column.**
* **Why (trace diagnosis)**: 8/10 cross-repo questions **miss a golden file entirely** (absent from the top-25, not merely low-ranked), almost always the FastAPI-side file. Querying both repos is *necessary but not sufficient*: the raw query, even scoped to FastAPI, is dominated by the Qdrant-integration phrasing and doesn't retrieve the specific FastAPI golden. This is what a query-refinement layer (per-repo focused sub-queries) would have to fix - but several cross-repo goldens may be inherently unretrievable because neither repo contains the integration code they point at. The oracle test (hand-written ideal per-repo sub-queries) is the cheap next experiment to tell those two cases apart before investing in an LLM refiner.

### Stage 2 - LLM query decomposition for cross-repo completeness (negative result)

* **Hypothesis**: Stage 0 proved querying both repos isn't enough - the raw query, even repo-scoped, is dominated by the cross-library framing and misses the non-dominant repo's golden. `ExpansionStrategy.DECOMPOSE` adds an LLM hop (`QueryDecomposer`, `src/retriever/query_decomposer.py`, Groq→Cerebras cascade, JSON mode, degrades to the raw query on any failure) that rewrites a cross-repo question into **one focused, repo-scoped sub-query per repo** - stripping the integration framing so each sub-query names only that library's own concept. Each sub-query is retrieved repo-scoped and the per-repo lists are interleaved round-robin by within-repo rank (dense scores aren't calibrated across sub-queries). Opt-in eval column via `run_eval --with-decompose` (needs API keys).
* **Result (Dense + Query Decomposition vs Dense baseline, `dataset_v4`)**: cross-repo **Complete MRR 0.014 → 0.023** - still ~0.02, **the gap is not closed**. It *does* lift the easier signals: cross-repo **Strict MRR 0.442 → 0.483** (best of any config), **Strict Recall@10 0.65 → 0.72** (best), and Repository Recall to 1.0 - so focused sub-queries genuinely recover *some* individual goldens. But "both golden files present together" stays near-zero. Costs **~8.8 s P95** (the LLM hop) and *lowers* overall Strict MRR (0.451 → 0.410) plus the qdrant category.
* **Decision: not shipped.** Production stays **Dense**; `DECOMPOSE` is kept as a documented ablation (same disposition as Stage 0 / ALL_REPOS). The decompose run is archived at `eval/archive/report_20260709_181133_*.md`; live `eval/report.md` remains the clean 5-config freeze (the column is opt-in only).
* **Conclusion - the gap is in the dataset, not the retriever.** Two structural fixes (ALL_REPOS, then focused per-repo sub-queries) both failed to move Complete MRR off ~0.02, while each *did* improve the strict/recall signals. That pattern is the signature of **synthetic goldens**: these cross-repo questions ask about integration glue that exists in *neither* repo, so their two "expected" files are topical framework-internal proxies (`applications.py` + `async_qdrant_client.py`, etc.), not files that actually answer the question. No retrieval technique can make a file that doesn't contain the answer rank as if it does. Closing cross-repo Complete MRR honestly requires **reframing the cross-repo goldens to the file in each repo that genuinely documents the primitive the developer needs** (often the concept's *doc* page, currently labelled `optional`), not another retrieval layer. Done in Decision 14 / Stage 3.

### Stage 3 - Golden reframing + sharpened decomposer (partial win, honest ceiling)

Applied Decision 14: relabelled the 3 synthetic cross-repo goldens to their verified-#1 usage docs, and sharpened the decomposer prompt to name specific API symbols. Re-ran the full ablation (`dataset_v4`, `--with-decompose`).

| Config | cross-repo Complete MRR | cross-repo Strict MRR | overall Strict MRR | P95 |
|:--|--:|--:|--:|--:|
| Dense (prod) | 0.014 | 0.442 | **0.451** | 89 ms |
| Hybrid | 0.083 | 0.385 | 0.421 | 87 ms |
| Hybrid + Repo Expansion | **0.083** | 0.443 | 0.445 | 287 ms |
| Hybrid + All-Repos | 0.086 | 0.323 | 0.370 | 287 ms |
| + Cross-Encoder | 0.044 | 0.424 | 0.398 | 12933 ms |
| Dense + Decomposition | 0.052 | **0.541** | 0.367 | 19077 ms |

* **What the relabel bought (zero-LLM)**: cross-repo **Complete MRR ~0.01 → ~0.083** on the hybrid configs - the goldens are now real answers the retriever can actually surface. This is the honest, defensible gain, and it needs no LLM.
* **What the decomposer bought**: cross-repo **Strict MRR 0.442 → 0.541** (best of any config) - focused per-repo sub-queries reliably surface the *first* golden. But it *loses* on cross-repo Complete (0.052 < hybrid's 0.083), wrecks single-repo (fastapi 0.475 → 0.319, qdrant 0.436 → 0.242 - it splits single-repo questions it shouldn't), and costs ~19 s P95. **Not shipped.**
* **Why the decomposer can't do better**: traces show the LLM (`qwen3-32b`) still emits generic sub-queries - for Q024 it retrieved `responses.py` not `encoders.py`; for Q030 it retrieved `async-tests.md` not the dependencies doc. The oracle's hand-written queries hit #1; the LLM's don't, and round-robin then buries the good hits under generic base-class files. Making the LLM match the oracle would mean putting the eval-answer symbols in the prompt - i.e. overfitting the 30 (Decision 5 / Decision 7 line). Declined.
* **The honest ceiling**: cross-repo **Complete MRR is capped at 0.5** (two goldens, earliest both present is ranks 1–2) and realistically sits ~0.08 because the second golden is always deep; cross-repo **Strict MRR** tops out ~0.54. **A cross-repo MRR of 0.70 is not honestly reachable on this benchmark** - the completeness metric cannot exceed 0.5 by construction, and the strict metric is bounded by how well an LLM can guess each library's exact API symbol. The defensible portfolio story is the *diagnosis* (two structural fixes ruled out, root cause traced to synthetic labels, dataset corrected, ceiling proven) - not a manufactured number.
* **Held-out check** (`dataset_v4_holdout.json`, 8 Qs, never tuned): Dense overall Strict MRR **0.542 ≥ 0.451** tuned → single-repo retrieval generalises, no overfitting from the relabel. The decomposer hurts single-repo on unseen data too (qdrant Strict 0.548 → 0.065), confirming it isn't a shippable blanket config. Its one cross-repo pair stays Complete MRR 0 across every config - the gap is real, not a tuning artifact.
* **Production**: switched to **Hybrid + Repo Expansion** - see Decision 15. `report.md` is the clean 5-config freeze; the decompose column is analysis-only (archived).