# Cross-Repository RAG

**Ask one question that spans two codebases — get an answer grounded in both.**

This system indexes the [FastAPI](https://github.com/fastapi/fastapi) and
[Qdrant Python client](https://github.com/qdrant/qdrant-client) repositories
*together* and answers integration questions no single doc site covers — e.g.
*"How should an `AsyncQdrantClient` be initialized inside a FastAPI lifespan?"* —
pulling evidence from **both** repos in one response.

[![Live Demo](https://img.shields.io/badge/live-crossrepo.tusharyadav.dev-2ea44f?style=flat-square)](https://crossrepo.tusharyadav.dev)
[![API](https://img.shields.io/badge/API-api.tusharyadav.dev%2Fdocs-blue?style=flat-square)](https://api.tusharyadav.dev/docs)
[![CI](https://github.com/IamTusharYadav/cross-repo-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/IamTusharYadav/cross-repo-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)

> ### 🔗 Try it live
> **Demo:** [https://crossrepo.tusharyadav.dev](https://crossrepo.tusharyadav.dev) &nbsp;·&nbsp; **API docs:** [https://api.tusharyadav.dev/docs](https://api.tusharyadav.dev/docs)
>
> Hosted on a Hetzner VPS using Docker Compose, with Caddy as a reverse proxy providing automatic Let's Encrypt TLS certificates. Uses Qdrant Cloud as the managed vector database for embedding storage, similarity search, and retrieval.

---

## The differentiator is the measurement

Most RAG portfolios show a pipeline. This one shows **evidence**. Every retrieval
claim is backed by a reproducible ablation (`eval/report.md`), and the design was
driven by results — including **negative** ones that led to *removing* features
rather than shipping them:

- A **cross-encoder reranker** was built, benchmarked, and **dropped** — it lowered
  MRR and cost 12 s/query.
- Two **cross-repo completeness** fixes (query-every-repo, LLM query decomposition)
  were built and **both failed** — which correctly diagnosed the gap as a *dataset*
  problem, not a retrieval one.
- Every decision, trade-off, and dead end is logged in
  [`docs/decisions.md`](docs/decisions.md) — 15 ADRs with benchmark tables.

---

## Results

Retrieval-only, **file-level exact** matching, 30 hand-written questions (10 FastAPI /
10 Qdrant / 10 cross-repo), chunks deduped to unique files before scoring. Full
methodology: [`eval/report.md`](eval/report.md) · [`docs/decisions.md`](docs/decisions.md).

| Config | Strict MRR | Complete MRR | Repo Recall | Recall@10 | P95 |
|:--|--:|--:|--:|--:|--:|
| Dense only | 0.451 | 0.286 | 0.917 | 0.65 | **74 ms** |
| Hybrid (Dense + BM25 + RRF) | 0.425 | 0.280 | 0.983 | 0.717 | 75 ms |
| **Hybrid + Repo Expansion** ⭐ | 0.445 | 0.284 | **0.983** | **0.717** | 220 ms |
| + Cross-Encoder | 0.404 | 0.246 | 0.983 | 0.70 | 12 399 ms |

**⭐ shipped config.** Dense and Hybrid + Repo Expansion *tie* on overall MRR
(0.451 vs 0.445), so the tiebreaker is the capability this project is about:
Hybrid + Repo Expansion wins **Repository Recall** (0.98 vs 0.92), **cross-repo
Complete MRR** (0.083 vs 0.014, **6×**), and Recall@10 — for ~150 ms. Plain Dense
is a one-line revert (`config.py`).

<details>
<summary><b>The most interesting finding — cross-repo completeness</b></summary>

`Complete MRR` (requires *all* golden files, not just the first) revealed that
cross-repo questions rarely retrieve *both* the FastAPI and Qdrant files — Strict
MRR and Repository Recall had hidden it. Two structural retrieval fixes both failed
to move it, which traced the root cause to **synthetic golden labels**: questions
pointing at framework-*internal* files that don't contain the answer. Relabeling
those to the genuine usage docs lifted cross-repo Complete MRR from ≈ 0.01 to ≈ 0.08
**with no LLM**. It stays low because the metric is **mathematically capped at 0.5**
for two-file questions (both can first co-occur at ranks 1–2). A held-out set
confirms no overfit (Dense Strict MRR 0.54 ≥ tuned 0.45). Full write-up:
[`docs/decisions.md`](docs/decisions.md), Decisions 13–15.
</details>

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion — incremental"]
        direction TB
        SRC[FastAPI + Qdrant<br/>source files] --> CH[AST + Markdown<br/>chunking]
        CH --> RD[redact secrets]
        RD --> EM[embed<br/>code-specific model]
        LED[(SQLite ledger<br/>SHA-256 · drift prune)] -. skip unchanged .-> CH
    end
    EM --> VDB[(Qdrant Cloud<br/>dense + BM25)]
    subgraph Query["Query — online, FastAPI"]
        direction TB
        Q[question] --> HS[hybrid search<br/>dense + BM25 + RRF]
        HS --> EX[repo-scoped<br/>expansion]
        EX --> CTX[token-budgeted<br/>context]
        CTX --> LLM[Amazon Bedrock<br/>2-model cascade · JSON]
        LLM --> ANS[answer + sources<br/>+ limitations]
    end
    VDB --> HS
```

| Layer | Location | Notes |
|:--|:--|:--|
| **Ingestion** | `src/ingest.py`, `src/chunkers/`, `src/db/` | Incremental: SHA-256 ledger, deterministic UUID5 IDs, drift pruning, deleted-file reconciliation |
| **Retrieval** | `src/retriever/` | Hybrid dense+BM25 (RRF), repo-scoped expansion; reranker & decomposition are pluggable strategies |
| **Generation** | `src/generation/`, `src/core/llm.py` | Two-model Bedrock cascade (Gemma 4 31B → gpt-oss-120b) with a daily spending cap, JSON-schema output, token-budgeted prompt |
| **API** | `src/main.py` | FastAPI — `/query`, `/retrieve`, `/health`, `/metrics` |
| **Website** | `web/` | Plain HTML, CSS and JavaScript, no build step: ask a question, search the code, accuracy results |
| **Config** | `src/core/config.py` | `pydantic-settings`; everything env-overridable |

**Stack:** FastAPI · Qdrant Cloud · `sentence-transformers` (`st-codesearch-distilroberta-base`, 768-d) ·
FastEmbed BM25 · Amazon Bedrock · Docker Compose · Caddy.

---

## Engineering highlights

- **Idempotent ingestion.** Re-running only re-embeds changed files (SHA-256 ledger),
  updates existing vectors in place (UUID5 identity), and prunes orphaned chunks — no
  re-embed-everything on each run.
- **Code-specific embeddings, chosen by A/B.** `st-codesearch-distilroberta-base` beat
  general-purpose `bge-base-en-v1.5` by **+19% MRR** *and* runs faster (it's distilled).
- **A benchmark you can trust.** Exact file-level matching, chunk→file dedupe, a
  Strict *and* Complete MRR split by category, a **held-out set** to check overfitting,
  and logic tests over the metric math, dedupe, reranker order, and prompt budget.
- **Grounded, structured output.** The model must answer only from retrieved context
  and returns `{ answer, supporting_symbols, limitations }`; a second
  Bedrock model takes over if the first fails, and calls stop at a daily budget.

---

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add your keys (below)

python -m src.ingest                                  # one-time: chunk + embed both repos → Qdrant
uvicorn src.main:app --reload                         # API  → http://localhost:8000
python -m http.server 8501 -d web                     # website → http://localhost:8501
```

`.env` keys: `QDRANT_URL`, `QDRANT_API_KEY`, `BEDROCK_API_KEY`.
Leave `QDRANT_URL` unset to use a local on-disk Qdrant.

**Query it:**

```bash
curl -s https://api.tusharyadav.dev/query -H 'content-type: application/json' \
  -d '{"query":"How should an AsyncQdrantClient be initialized in a FastAPI lifespan?"}' | jq .answer
```

**Reproduce the benchmark:**

```bash
python -m eval.run_eval        # writes eval/report.md + per-question traces
pytest -q                      # Python tests
node --test web/text.test.mjs  # website tests
```

---

## Docker

Qdrant is cloud-hosted, so only the API and the website run from this file:

```bash
docker network create edge     # once; the reverse proxy joins this network
docker compose up --build      # api :8000 · website :8501
```

The embedding models are baked into the image at build time (no cold download on
first query). See [`Dockerfile`](Dockerfile) and [`docker-compose.yml`](docker-compose.yml).

## Deployment

The live demo runs on a **Hetzner CX** instance (2 vCPU / 4 GB, Nuremberg) via
Docker Compose. **Caddy** reverse-proxies the website and API and provisions
**automatic Let's Encrypt TLS** — no certbot, auto-renewing. Qdrant stays on Qdrant
Cloud (Frankfurt); the LLM cascade is API-hosted, so the box only runs a distilled
embedder + BM25 (~1.5 GB RAM). A Hetzner firewall restricts inbound to 22/80/443.

---

## Configuration

| Env var | Default | Meaning |
|:--|:--|:--|
| `RERANKER_STRATEGY` | `none` | `none` / `ast` / `cross_encoder` / `ast_cross_encoder` — cross-encoder off by default (it lost the ablation) |
| `DENSE_EMBEDDING_MODEL` | `st-codesearch-distilroberta-base` | Swap the dense model by env; `bge-base-en-v1.5` is the documented revert |
| `LLM_DAILY_BUDGET_USD` | `0.50` | LLM calls stop for the day (UTC) at this amount |
| `BEDROCK_REGION` | `eu-central-1` | AWS region for the Bedrock models |
| `CORS_ORIGINS` | `["*"]` | JSON list of browser origins allowed to call the API |
| `LOG_LEVEL` | `INFO` | Root log level |

## Scope

Public code only, no personal data. Secret/PII redaction is regex-based (secrets,
plus email/IP in Markdown). Streaming, GPU inference, and auth are intentionally out
of scope for a portfolio demo — see [`docs/decisions.md`](docs/decisions.md) for the
reasoning behind every such call.

