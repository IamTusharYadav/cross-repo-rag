# Cross-Repository RAG

Answer technical questions that span **multiple codebases at once**. This system
indexes the [FastAPI](https://github.com/fastapi/fastapi) and
[Qdrant Python client](https://github.com/qdrant/qdrant-client) repositories
together and answers cross-library questions — e.g. *"How do I initialize a
Qdrant client and use it inside a FastAPI application?"* — pulling evidence from
both repos in a single response.

The differentiator is not the pipeline; it's the **measurement**. Every retrieval
claim is backed by a reproducible ablation (`eval/report.md`), including a
negative result that led to *removing* a feature.

---

## What it does

- **Incremental ingestion** — AST-aware Python chunking + Markdown header
  chunking, SHA-256 change detection in SQLite, deterministic UUID5 point IDs,
  post-upsert drift pruning, and deleted-file reconciliation. Re-running only
  re-embeds what changed.
- **Dense retrieval** — a code-specific embedding model
  (`st-codesearch-distilroberta-base`), chosen by A/B over general-purpose
  `bge-base-en-v1.5` (+19% MRR). BM25 fusion, repository-scoped expansion, and a
  cross-encoder are all implemented and benchmarked — and each *lost* to plain
  dense on this corpus (see Results).
- **Grounded generation** — a Groq→Cerebras model cascade with strict JSON output
  (answer / supporting symbols / limitations) and a token-budgeted context.
- **Honest evaluation** — 30 hand-written questions (10 FastAPI, 10 Qdrant, 10
  cross-repo), scored on strict MRR, Repository Recall, and Recall@k.

## Results (v4, 2026-07-09)

Retrieval-only, **file-level exact** matching, 30 questions (chunks deduped to
unique files before scoring). Full table + methodology in
[`eval/report.md`](eval/report.md) and [`docs/decisions.md`](docs/decisions.md).

| Config | Strict MRR | Complete MRR | Repo Recall | Recall@10 | P95 |
|:--|--:|--:|--:|--:|--:|
| **Dense only** ⭐ | **0.451** | **0.286** | 0.917 | 0.65 | **71 ms** |
| Hybrid (Dense + BM25 + RRF) | 0.437 | 0.270 | 0.983 | 0.683 | 61 ms |
| Hybrid + Repo Expansion | 0.403 | 0.253 | 0.983 | 0.683 | 181 ms |
| + Cross-Encoder | 0.367 | 0.225 | 0.983 | 0.683 | 12687 ms |

⭐ = shipped production config. Three measured decisions drive it:

- **Embedding A/B:** a code-specific model (`st-codesearch-distilroberta-base`)
  beat general-purpose `bge-base-en-v1.5` (+19% MRR) and runs faster — it's
  distilled. bge is a one-line revert in `config.py`.
- **Dense beats "more":** BM25 fusion, repo expansion, and a cross-encoder each
  *lowered* MRR here. Hybrid buys marginally higher Repository Recall (0.98 vs
  0.92) — a documented trade-off.
- **Honest limitation — cross-repo is half-solved.** `Complete MRR` (requires
  *all* golden files, not just the first) exposes that cross-repo questions
  almost never retrieve *both* the FastAPI and Qdrant golden files (cross-repo
  Complete MRR ≈ 0.01). Strict MRR and Repository Recall hid this. On a
  **held-out** set the single-repo results generalize (Dense Strict MRR 0.54 ≥
  tuned 0.45), so the system isn't overfit — cross-repo *completeness* is the
  genuine open problem. The dataset + metrics were audited and corrected in
  [`docs/decisions.md`](docs/decisions.md) (Decision 13).

## Architecture

```
             ingest.py (CLI, incremental)              query (FastAPI /query)
                     │                                          │
   AST + Markdown chunk → redact → embed ──┐        embed(query) → hybrid search
                     │                     ▼                     │ (dense + BM25, RRF)
             SQLite ledger          Qdrant Cloud  ◄─────── repo-scoped expansion
          (SHA-256, drift prune)   (dense + sparse)                │
                                                          token-budgeted context
                                                                  │
                                                    Groq → Cerebras cascade (JSON)
                                                                  │
                                                       answer + symbols + limits
```

- API: `src/main.py` (FastAPI). Retrieval: `src/retriever/`. Generation:
  `src/generation/`. Ingestion: `src/ingest.py` + `src/db/`. Config:
  `src/core/config.py` (pydantic-settings). Dashboard: `app.py` (Streamlit).

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use source .venv/bin/activate on *nix
pip install -r requirements.txt
cp .env.example .env                                 # fill in the keys below
python -m src.ingest                                 # one-time: chunk + embed both repos into Qdrant
uvicorn src.main:app --reload                        # API on :8000
streamlit run app.py                                 # dashboard on :8501
```

`.env` keys: `QDRANT_URL`, `QDRANT_API_KEY`, `GROQ_API_KEY`, `CEREBRAS_API_KEY`.
`QDRANT_URL` is optional — leave it unset to use a local on-disk Qdrant.

### Query it

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"How do I initialize a Qdrant client inside a FastAPI app?"}' | jq .answer
```

`GET /health` reports subsystem status; `GET /metrics` reports the active models.

### Reproduce the benchmark

```bash
python -m eval.run_eval        # writes eval/report.md + per-question traces
pytest -q                      # 25 logic tests (metrics math, complete-MRR, dedupe, reranker order, redaction, budget)
```

## Docker

Qdrant is cloud-hosted, so only the app + dashboard run in containers:

```bash
docker compose up --build      # api :8000, dashboard :8501
```

Models (`st-codesearch-distilroberta-base` + the BM25 sparse model) are
downloaded during the image build and cached in a volume. See `Dockerfile` and
`docker-compose.yml`.

## Configuration knobs

| Env var | Default | Meaning |
|:--|:--|:--|
| `RERANKER_STRATEGY` | `none` | `none` / `ast` / `cross_encoder` / `ast_cross_encoder`. Cross-encoder is off by default (see Benchmark E). |
| `CORS_ORIGINS` | `["*"]` | JSON list of browser origins allowed to call the API. |
| `LOG_LEVEL` | `INFO` | Root log level. |

## Scope

Public code only, no personal data. PII redaction is regex-based (secrets, and
email/IP in Markdown). Streaming, GPU inference, and auth are intentionally out
of scope for a portfolio demo.
