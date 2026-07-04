# Argus — Deployment Guide

## Runtime shapes

| Shape | Dispatcher | Infra | Use for |
|---|---|---|---|
| In-process | `local` (default) | none | CLI, demo, tests, small repos |
| Single node | `arq` | Redis + shared volume | team deployments; per-role worker scaling |
| Cloud | `arq` | Redis + Postgres + Chroma server | larger installs (see below) |

The pipeline code is identical in all three — only configuration changes (ADR-0001/0006).

## Single node (docker compose)

```bash
docker compose up --build
# scale one agent independently:
docker compose up --scale worker-security=3
```

Services: `api` (FastAPI gateway, port 8000), `worker-security` / `worker-correctness` /
`worker-maintainability` (one arq queue each; scale per role), `redis`. SQLite + embedded
Chroma live on the shared `argus-data` volume — the API and workers must share it, which is
why this shape is single-node.

Smoke test:

```bash
curl localhost:8000/healthz
docker compose run --rm api python -m argus.cli demo   # offline, no keys
```

Provider keys are passed through from the host environment (see `compose.yaml` /
`.env.example`): `ARGUS_LLM_PROVIDER=gemini GEMINI_API_KEY=... docker compose up`.

## Scaling beyond one node

Two stateful pieces pin the compose setup to one node. Both are behind protocols and swap by
configuration:

1. **Relational store** — SQLite → Postgres: set
   `ARGUS_DB_URL=postgresql+psycopg://user:pass@host/argus` (SQLAlchemy; add the driver to the
   image). No code changes.
2. **Vector store** — embedded Chroma → Chroma server: run `chromadb/chroma` and set
   `ARGUS_CHROMA_URL=http://chroma:8000`. The BM25 sidecar currently persists to the data
   volume; multi-node installs should keep the indexer and API on nodes sharing that volume or
   re-index per node (documented limitation, `rag/indexer.py`).

With those two moved out, `api` and each `worker-<role>` are stateless containers: run them on
any orchestrator (ECS services, Kubernetes Deployments — one per role — with Redis as the only
coordination point). Per-role autoscaling maps to queue depth (e.g. KEDA's Redis scaler on
`argus:queue:security`).

### Cloud Run / serverless note

`POST /reviews` runs work in a background task; serverless platforms that freeze CPU after the
response will kill in-flight reviews, and local disk is ephemeral. On such platforms run the
worker shape (arq) on an always-on service (Cloud Run jobs / a small VM) and point everything
at managed Postgres + a hosted vector store. The simplest credible cloud deployment of v1 is a
**single VM running docker compose** behind a reverse proxy — cheap, boring, sufficient.

## Configuration reference

All settings are environment variables with the `ARGUS_` prefix (`src/argus/config.py` is the
authoritative list; `.env.example` documents the common ones). Key groups:

- **Provider**: `ARGUS_LLM_PROVIDER` (+ `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` /
  `ARGUS_OPENAI_BASE_URL`, `ARGUS_OPENAI_MODEL`)
- **Serving**: `ARGUS_DISPATCHER` (`local`|`arq`), `ARGUS_REDIS_URL`, `ARGUS_WORKER_ROLES`
  (exactly one role per worker process)
- **Storage**: `ARGUS_DATA_DIR`, `ARGUS_DB_URL`, `ARGUS_CHROMA_URL`
- **RAG**: `ARGUS_EMBEDDER` (`auto`|`fastembed`|`hash`), `ARGUS_RETRIEVAL_TOP_K`
- **Learning**: `ARGUS_SUPPRESSION_MIN_N`, `ARGUS_SUPPRESSION_BOUND`,
  `ARGUS_DISTILL_EVERY_N_EVENTS`, `ARGUS_EXEMPLAR_TOP_K`, `ARGUS_BACKOFF_TAU`

## Operational notes

- **Images are lean** (~400 MB): no torch, no model weights. `fastembed` (ONNX embeddings,
  ~130 MB model downloaded at first use) is an optional extra; the default in containers is the
  deterministic hash embedder unless you install `[embeddings]` and set `ARGUS_EMBEDDER=fastembed`.
- **Health**: `GET /healthz`; the Dockerfile ships a container HEALTHCHECK.
- **Non-root**: containers run as uid 1000 with a dedicated `/data` volume.
- **Cost visibility**: every report carries per-run token usage (`stats.usage`) split by
  provider/model.
- **CI**: `.github/workflows/ci.yml` — ruff + full offline test suite + Docker build + an
  in-container demo smoke test on every push.
