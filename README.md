# Cross-Repository RAG

**Ask one question about an app that is split across two repositories, and get one answer from the code of both.**

Many applications keep their frontend in one repository and their backend in another. To find out how the whole thing
works, you trace the code by hand, or ask about each repository separately and join the two answers yourself. Ordinary
RAG usually finds only part of the code: here, hybrid search found everything needed for 3 of 14 questions. Linking the
two repositories raised that to 13 of 14.

**The example is [Saleor](https://github.com/saleor/saleor)**, an open-source online shop whose
[frontend](https://github.com/saleor/saleor-dashboard) (TypeScript) and backend (Python) live in different repositories.
Ask *"If I delete a product that is still in a draft order, what happens to that order?"* and the app follows the
request from the frontend into the backend code that handles it, then answers from both.

[![Live Demo](https://img.shields.io/badge/live-crossrepo.tusharyadav.dev-2ea44f?style=flat-square)](https://crossrepo.tusharyadav.dev)
[![API](https://img.shields.io/badge/API-api.tusharyadav.dev%2Fdocs-blue?style=flat-square)](https://api.tusharyadav.dev/docs)
[![CI](https://github.com/IamTusharYadav/cross-repo-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/IamTusharYadav/cross-repo-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)

> ### 🔗 Try it live
> **Demo:** [https://crossrepo.tusharyadav.dev](https://crossrepo.tusharyadav.dev) &nbsp;·&nbsp; **API docs:** [https://api.tusharyadav.dev/docs](https://api.tusharyadav.dev/docs)
>
> Hosted on a Hetzner VPS using Docker Compose, with Caddy as a reverse proxy providing automatic Let's Encrypt TLS certificates. Uses Qdrant Cloud as the managed vector database for embedding storage, similarity search, and retrieval.

---

## Results

Fourteen plain-words questions that were not used while building the app, each with the facts a right answer must
state, written from Saleor's source beforehand:

| Measure | Result |
|:--|--:|
| Facts stated (most are conditions or exceptions) | **33/37** |
| Answers that state every fact | **11/14** |
| Questions where the AI got all the code it needs | **13/14** |
| The same with ordinary hybrid search | 3/14 |
| Off-topic questions and prompt tricks declined | **7/7** |

One fact was contradicted. Citations are checked without AI; the facts are marked by a different model from the one that
answers. It is a small test with an imperfect grader. Every question, miss and limit is in
[`eval/saleor_report.md`](eval/saleor_report.md).

**Linking the repositories is what made it work.** Both searches used the same index, questions and prompt size. What
was added is finding the request a question is about, then following it into both repositories and the functions it uses.

**Speed and cost.** The live API answers a new question in 5.2 seconds (median of 24 questions, 2.8 to 15.8) and it costs
about $0.0016 in AI calls (median of the same 24). A repeat question comes back in under a second. Measured on 28 December 2026.

**Guardrails.** Off-topic questions are turned away before an answer is paid for. A file or name that isn't in the code
the AI read puts a warning on the answer. Each visitor gets 10 questions a minute and 60 a day, inside a daily spending cap.

**Repeat questions are free.** Answers are saved for 30 days, or until the backend code changes, and survive a restart.
Questions are stored only as a hash.

**Why ordinary search fails here.** People say "delete one size of a product"; the code says
`productVariantDelete`. The operation name is the one thing both repositories share, so a small AI call picks it from
the list of shared operations, and the rest is a lookup.

**Using it on other repositories.** The link is a GraphQL operation name, read from TypeScript on one side and Python on
the other. Another pair needs a name both sides share, such as a REST route, code that reads it, and its own prompt
wording. Without a shared name there is nothing to follow, which is what happened with the first pair below.

**How it got here.** The first version covered FastAPI and the Qdrant client. Two attempts to fix its two-repository
questions failed, because neither repository mentions the other: there was nothing to find. That work, including the
features that were measured and dropped, is in [`docs/decisions.md`](docs/decisions.md) and
[`eval/report.md`](eval/report.md).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion — incremental"]
        direction TB
        SRC[Saleor dashboard + backend<br/>TypeScript + Python] --> CH[AST chunking<br/>+ operation links]
        CH --> RD[redact secrets]
        RD --> EM[embed<br/>code-specific model]
        LED[(SQLite ledger<br/>SHA-256 · drift prune)] -. skip unchanged .-> CH
    end
    EM --> VDB[(Qdrant Cloud<br/>dense + BM25)]
    subgraph Query["Query — online, FastAPI"]
        direction TB
        Q[question] --> PK[AI picks the<br/>shared operation]
        PK --> HS[code on both sides of it<br/>+ hybrid search per repo]
        HS --> CTX[token-budgeted<br/>context]
        CTX --> LLM[Amazon Bedrock<br/>2-model cascade · JSON]
        LLM --> ANS[answer + sources<br/>+ limitations]
    end
    VDB --> HS
```

| Layer | Location | Notes |
|:--|:--|:--|
| **Ingestion** | `src/ingest.py`, `src/chunkers/`, `src/db/` | Incremental: SHA-256 ledger, deterministic UUID5 IDs, drift pruning, deleted-file reconciliation |
| **Retrieval** | `src/retriever/` | Picks the GraphQL operation, follows it to both sides, then hybrid dense+BM25 (RRF) per repository; other strategies stay pluggable |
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
  general-purpose `bge-base-en-v1.5` by **+19% MRR** on the first corpus *and* runs faster (it's distilled).
- **Features dropped on evidence.** On the first corpus a cross-encoder reranker took 12.4 s instead of 0.2 s (P95) and
  lowered MRR from 0.445 to 0.404, so it is off. Asking an AI to split each question didn't pay off either.
- **Two languages, one link.** TypeScript is split with tree-sitter and Python with `ast`. A component that calls
  `useOrderCancelMutation` and the class behind `order_cancel = OrderCancel.Field()` both carry `orderCancel`.
- **Grounded, structured output.** The model must answer only from retrieved context
  and returns `{ answer, supporting_symbols, limitations }`; a second
  Bedrock model takes over if the first fails, and calls stop at a daily budget.
- **Tested and deployed automatically.** 120 tests (110 Python, 10 website) run on every push, and `main` deploys only if
  they pass.

---

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add your keys (below)

# The code to index, at the commits the site links to
git clone --filter=blob:none --no-checkout https://github.com/saleor/saleor data/saleor
git -C data/saleor sparse-checkout set --no-cone saleor/{order,product,warehouse,csv,payment,invoice,permission}/ \
  saleor/graphql/{order,product,warehouse,csv,payment,invoice}/
git -C data/saleor checkout 30e96205b5ec2045a8f298aea62f831a296eecfe
git clone --filter=blob:none --no-checkout https://github.com/saleor/saleor-dashboard data/saleor-dashboard
git -C data/saleor-dashboard sparse-checkout set --no-cone src/orders/ src/products/
git -C data/saleor-dashboard checkout 8c99bf172c21abf86785fa2b9e5829d0deef21ba

python -m src.ingest                                  # one-time: chunk + embed both repos → Qdrant (~20 min on a CPU)
uvicorn src.main:app --reload                         # API  → http://localhost:8000
python -m http.server 8501 -d web                     # website → http://localhost:8501
```

`.env` keys: `QDRANT_URL`, `QDRANT_API_KEY`, `BEDROCK_API_KEY`.
Leave `QDRANT_URL` unset to use a local on-disk Qdrant.

**Query it:**

```bash
curl -s https://api.tusharyadav.dev/query -H 'content-type: application/json' \
  -d '{"query":"Is the customer emailed when staff change the tracking number?"}' | jq .answer
```

**Reproduce the benchmark:**

```bash
python eval/run_saleor.py data holdout   # needs a local index (QDRANT_URL unset) and BEDROCK_API_KEY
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

