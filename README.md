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

## Results (2026-07-09)

Retrieval-only, file-level strict matching, 30 questions. Full table +
methodology in [`eval/report.md`](eval/report.md) and
[`docs/decisions.md`](docs/decisions.md).

| Config | Strict MRR | Repository Recall | Recall@10 | P95 latency |
|:--|--:|--:|--:|--:|
| **Dense only** ⭐ | **0.340** | 0.867 | 0.511 | **69 ms** |
| Hybrid (Dense + BM25 + RRF) | 0.304 | 0.950 | 0.483 | 63 ms |
| Hybrid + Repo Expansion | 0.268 | 0.950 | 0.483 | 172 ms |
| + Cross-Encoder | 0.283 | 0.967 | 0.561 | 8602 ms |

⭐ = shipped production config. Two measured decisions drive it:

- **Embedding A/B:** a code-specific model (`st-codesearch-distilroberta-base`)
  beat general-purpose `bge-base-en-v1.5` by **+19% Strict MRR** (+57% on
  cross-repo questions) *and* runs faster — it's distilled. bge is kept as a
  one-line revert in `config.py`.
- **Dense beats "more":** BM25 fusion, repo expansion, and a cross-encoder each
  *lowered* MRR here. Hybrid buys higher Repository Recall (0.95 vs 0.87) at the
  cost of ranking quality — a documented trade-off, not an oversight.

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
pytest -q                      # 20 logic tests (metrics math, reranker order, redaction, budget, ledger)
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
