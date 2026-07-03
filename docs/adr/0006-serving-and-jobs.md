# ADR-0006: Serving — thin FastAPI gateway, arq for async jobs

**Status:** Accepted · 2026-07-03

## Context
Reviews can take minutes with real LLMs; the API must accept work, survive restarts,
and support the per-role scaling from ADR-0001. Candidates: FastAPI BackgroundTasks,
raw Redis Streams, arq, Celery.

## Decision
- FastAPI is a thin gateway: `POST /reviews` validates, persists a run record,
  dispatches via the configured `TaskDispatcher`, returns `202 + run_id`;
  `GET /reviews/{run_id}` serves state/report; feedback and memory-stats endpoints
  read/write the memory service directly.
- Async execution uses **arq** on Redis (retries, timeouts, results for free; asyncio-
  native; tiny). One queue per agent role. BackgroundTasks rejected (in-process, dies
  with the API); raw Streams rejected (reimplementing arq); Celery rejected (weight).
- The CLI and offline demo run the identical pipeline in-process via
  `LocalDispatcher` — no Redis required.

## Consequences
- Server mode has exactly one broker dependency (Redis), reused for nothing else.
- The core pipeline stays synchronous and simple; async exists only at the edges
  (API handlers, arq worker shims).
