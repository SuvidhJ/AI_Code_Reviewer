# Argus — System Architecture

**Status:** Approved · **Version:** 1.0 · **Date:** 2026-07-03
Decisions were produced by a design panel of three independent architecture proposals
(operational-simplicity, distributed-systems, and ML-quality priorities) and synthesized;
individual decisions are recorded as ADRs in `docs/adr/`.

## 1. Overview

Argus is a **modular monolith**: one Python package, one Docker image, in which each
agent is a stateless logical component behind a common `Agent` protocol. Components
communicate **only** through versioned Pydantic contracts, and a transport abstraction
lets the same agents run in-process (CLI, tests, demo) or as horizontally scaled queue
workers (server mode) without code changes.

```
                ┌────────────┐   ┌─────────┐
   CLI (typer)  │  FastAPI   │   │ GitHub  │ (extension point)
      │         │  gateway   │   │ webhook │
      └────┬────┴─────┬──────┘   └────┬────┘
           ▼          ▼               ▼
      ┌─────────────────────────────────────┐
      │            Orchestrator             │  plan → dispatch → aggregate
      │ (dedupe, verify, calibrate, rank)   │  → verify → calibrate → rank
      └──┬────────┬─────────┬──────────┬────┘
         ▼        ▼         ▼          ▼        A2A: Envelope[AgentTask] /
   ┌─────────┐ ┌───────┐ ┌────────┐ ┌────────┐  Envelope[AgentReport]
   │ Static  │ │Security│ │Correct-│ │Maintain│  via TaskDispatcher
   │ Analysis│ │ (LLM) │ │ness LLM│ │ability │  (Local | Arq/Redis)
   └────┬────┘ └───┬───┘ └───┬────┘ └───┬────┘
        │          └─────────┼──────────┘
        ▼                    ▼
  ┌──────────┐   ┌─────────────────────────┐   ┌──────────────────┐
  │ AST      │   │ Context providers        │   │ LLM layer        │
  │ engine   │   │ • RAG retriever (Chroma) │   │ Gemini │ Claude  │
  │ (facts + │   │ • Memory (exemplars,     │   │ OpenAI-compat    │
  │ findings)│   │   priors, guidelines)    │   │ (Ollama…) │ Fake │
  └──────────┘   └─────────────────────────┘   └──────────────────┘
                             │
                   ┌─────────┴─────────┐
                   │ SQLite (SQLAlchemy)│  reviews, findings, feedback,
                   │ Chroma (embedded)  │  calibration state, exemplars
                   └───────────────────┘
```

## 2. Package layout

```
src/argus/
  config.py            # pydantic-settings, ARGUS_* env vars
  schemas/             # A2A contracts (the only coupling between components)
    common.py          # enums: Severity, Category, AgentRole, Verdict …
    findings.py        # Finding, CodeFact, fingerprinting helpers
    review.py          # ReviewRequest, ReviewReport, AgentTask, AgentReport, Envelope
    feedback.py        # FeedbackEvent, CalibrationKey/State, MemoryContext
    llm.py             # LLMRequest, LLMResponse, LLMUsage
  llm/                 # provider-independent LLM access
    base.py            # LLMClient protocol + structured-output repair loop
    fake.py gemini.py anthropic_.py openai_compat.py factory.py
  analysis/            # deterministic AST engine
    engine.py facts.py metrics.py rules/…
  rag/                 # chunker.py embeddings.py store.py retriever.py indexer.py
  memory/              # store.py calibration.py exemplars.py guidelines.py service.py
  agents/              # base.py factory.py orchestrator.py verifier.py prompts.py
  transport/           # base.py local.py arq_worker.py
  api/                 # server.py
  cli.py demo.py diff.py sarif.py ids.py
prompts/               # <role>.v<N>.md — versioned system prompts
examples/sample_project/
tests/                 # unit + integration (all offline-deterministic)
docs/                  # PRD, this file, adr/, deployment.md, evaluation.md
```

## 3. Data flow of one review

1. **Request** — `ReviewRequest{repo_path, target_files?, run_id}` via CLI or `POST /reviews`.
2. **Static pass** — the AST engine parses each file once, producing `CodeFact`s
   (per-symbol metrics, imports, call info) and deterministic `Finding`s (source=`ast`).
3. **Context build** — for each target file the orchestrator assembles an `AgentTask`:
   file content, relevant `CodeFact`s, top-k retrieved chunks (hybrid dense+BM25 over the
   indexed repo), and `MemoryContext` (calibration priors, similar past feedback
   exemplars, current distilled guidelines).
4. **Fan-out** — `Envelope[AgentTask]` is dispatched to each enabled reviewer agent via
   the configured `TaskDispatcher`. Agents are stateless: same input → same task.
5. **LLM review** — each specialist renders its versioned prompt, calls the configured
   `LLMClient`, and returns `Envelope[AgentReport]` with schema-validated findings.
   With `ARGUS_AGENTIC_REVIEW` on, a specialist may run bounded investigation rounds
   first (ADR-0008): its structured output can request read_file/grep/search_code/
   list_files lookups, which are executed against a sandboxed toolbox and fed back.
6. **Aggregate** — orchestrator merges AST + LLM findings and dedupes: identical
   fingerprints collapse, and an LLM finding at the same (file, category, line)
   as an AST finding is dropped in favour of the certain AST one. In diff mode,
   findings outside the changed lines are moved out of scope.
7. **Verify (ADR-0007)** — every surviving LLM finding is re-examined against the
   full file it cites by a verification agent (confirm/reject + calibrated
   confidence). Rejected or below-threshold findings move to the suppressed
   appendix with the verifier's reason. AST findings skip this step.
8. **Calibrate + rank** — the memory applies acceptance posteriors (rank score =
   severity weight × acceptance posterior × confidence), suppresses findings past
   the suppression rule, and the orchestrator persists a `ReviewReport`.
9. **Feedback** — `POST /findings/{fingerprint}/feedback` (or CLI) records accept /
   reject / edit; memory updates calibration counts and stores an exemplar embedding;
   every N events guideline distillation is eligible.
10. **Next run** — steps 3–8 consume the updated memory: ranking shifts, suppressions
    apply, exemplars and guidelines steer the LLM itself.

## 4. Key mechanisms

### 4.1 Finding fingerprints (stability across runs)
`sha256(source_kind | rule_id-or-category | file_relpath | symbol_qualname | normalized_snippet)`
— line numbers are **excluded**, so reformatting or moving unrelated code does not
change identity; changing the flagged code does. This is what lets feedback attach to
"the same finding" across runs.

### 4.2 Calibration (learning, mechanism 1)
Per key, a Beta-Bernoulli acceptance posterior: `alpha = alpha0 + accepts + 0.7·edits`,
`beta = beta0 + rejects + 0.3·edits`. Keys form a backoff hierarchy —
**fingerprint → rule_id → (category, agent) → global** — and the deepest key with
observations is used, shrunk toward its parent with pseudo-count τ=5.
- `acceptance_prob = alpha_eff / (alpha_eff + beta_eff)`
- `rank_score = severity_weight · acceptance_prob · confidence`
- **Suppression** when direct n ≥ 5 and the ~90% upper credible bound
  (normal approximation: mean + 1.2816·sd) < 0.30, or the exact fingerprint has ≥ 2
  rejections. Suppressed findings are kept in the report appendix, never silently dropped.
- **Cold start:** shipped category priors (e.g. security Beta(6,2), correctness
  Beta(5,3), maintainability Beta(3,5)); nothing can be suppressed before 5 direct
  observations.

### 4.3 Exemplars (learning, mechanism 2)
Every feedback event embeds `finding message + code excerpt + verdict (+ edit text)`
into a `feedback` vector collection. At review time the top-3 most similar exemplars
are injected into the specialist prompt as "prior team decisions" — this steers the
LLM on novel findings that calibration keys cannot reach.

### 4.4 Guidelines (learning, mechanism 3)
`argus memory distill` (or automatically after N feedback events) runs an LLM pass that
compresses accumulated feedback into a short versioned team-guidelines document,
injected into every specialist prompt.

### 4.5 Verification pass (precision, ADR-0007)
LLM findings are re-judged with **full-file context** before anyone sees them:
one structured-output call per cited file returns confirm/reject + calibrated
confidence per candidate. Rejections and confirmations below
`ARGUS_VERIFY_THRESHOLD` are suppressed (appendix + SARIF `suppressions`, never
dropped); confirmed findings adopt the verifier's confidence for ranking. The
pass fails open — an unverifiable finding is still a finding. This is the
run-time complement to calibration's cross-run learning: verification kills
findings that are *wrong*, calibration kills findings the team *doesn't want*.

### 4.6 LLM provider independence
`LLMClient.complete_structured(request) -> (parsed_model, usage)` is the only entry
point agents use. Adapters: `gemini` (google-genai, native `response_schema`),
`anthropic` (`messages.parse`), `openai_compat` (httpx against any OpenAI-compatible
`base_url` — OpenAI, Ollama, vLLM, LM Studio), `fake` (deterministic, keyed on task
content). The base layer always re-validates against the Pydantic schema and performs
**one repair retry** feeding validation errors back to the model. Agent output schemas
use only primitive/enum/list fields for maximum cross-provider schema compatibility.
Provider SDKs are optional extras and imported lazily.

### 4.7 Agentic investigation (ADR-0008)
Any agent response may carry `requests` — read-only lookups (`read_file`, `grep`,
`search_code`, `list_files`) executed against a repo-root-sandboxed toolbox and
appended to the prompt for another round. Implemented as structured-output
rounds rather than native function calling so every provider (including local
models and the fake) behaves identically. Budgets are free-tier native: zero
extra calls when no investigation is requested, `ARGUS_AGENT_MAX_ROUNDS` caps
the loop, and a process-wide `ARGUS_LLM_RPM` sliding-window limiter keeps
concurrent fan-out under request-budgeted free quotas (Gemini free, GitHub
Models). Verifier: on by default; reviewers: opt-in.

### 4.8 Transport & independent scaling
`TaskDispatcher` protocol with two implementations:
- `LocalDispatcher` — in-process, ThreadPool fan-out. Default for CLI/tests/demo.
- `ArqDispatcher` — one Redis queue per agent role (`argus:queue:security` …). A worker
  container started with `ARGUS_WORKER_ROLES=security` consumes only that queue, so
  `docker compose up --scale worker-security=3` scales exactly one agent. Retries and
  timeouts come from arq; envelopes are idempotent by `task_id`.

## 5. Storage

| Store | Tech | Contents |
|---|---|---|
| Relational | SQLite via SQLAlchemy (WAL); Postgres-ready via URL | reviews, findings, feedback events, calibration state, guideline versions |
| Vector | ChromaDB embedded (`PersistentClient`); server mode via URL | `code:{repo}` chunks, `feedback:{repo}` exemplars |
| Prompts | versioned files in `prompts/` | per-agent system prompts |

## 6. Testing strategy

- **Unit:** every AST rule has positive/negative fixtures; fingerprint invariance
  (reformat/shift lines → same; change code → different); calibration math against
  closed-form values; chunker span round-trip; hash-embedder determinism; BM25/RRF.
- **Integration (offline):** full pipeline with FakeLLM + hash embedder — index →
  review → feedback → re-review asserting exact suppressions and rank moves (the
  learning loop is a CI-enforced invariant, not a claim).
- **Adapter tests:** each LLM adapter tested against a stubbed HTTP/SDK boundary;
  live smoke tests (`-m live`) run only when a real key is present.

## 7. Deployment

- **Dockerfile:** multi-stage, slim base, non-root user, no model weights baked in.
- **docker-compose:** `api`, `worker` (scalable per role), `redis`, shared `data/`
  volume. Offline demo profile needs no external services at all.
- **Cloud path:** documented in `docs/deployment.md` — single-VM compose, Cloud Run /
  ECS notes, and what changes at scale (Postgres, Chroma server / managed vector DB).
- **CI:** GitHub Actions — ruff + pytest (offline) on every push; Docker build check.
