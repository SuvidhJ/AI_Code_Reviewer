# Argus — Product Requirements Document

**Status:** Approved · **Version:** 1.0 · **Date:** 2026-07-03

## 1. Problem Statement

Code review is a bottleneck: reviewers spend time on mechanical issues (complexity,
dangerous patterns, style) that could be automated, while automated tools (linters)
produce noisy, context-free findings that teams learn to ignore. Existing AI review
tools do not adapt to a team's standards — they repeat suggestions the team has
already rejected.

**Argus** is a multi-agent code-review system that combines deterministic AST static
analysis, LLM-powered specialist reviewers grounded by RAG retrieval over the target
repository, and a stateful memory that learns from reviewer feedback so the quality
and relevance of suggestions measurably improves over time.

## 2. Goals

| # | Goal | Success signal |
|---|------|----------------|
| G1 | Produce accurate, deduplicated, ranked review findings for a Python codebase | End-to-end review of a sample repo yields correct AST findings + grounded LLM findings |
| G2 | Learn from reviewer feedback | After rejecting a finding category repeatedly, similar findings are demonstrably suppressed/downranked in the next run; accepted patterns are boosted. Demo script shows before/after |
| G3 | Clean agent-to-agent contracts | Every inter-component message is a versioned Pydantic schema; any agent can be scaled or its prompt iterated without touching others |
| G4 | Run anywhere | Full pipeline runs with zero API keys (offline mode); Docker Compose brings the whole system up; cloud deployment path documented |
| G5 | Professional engineering bar | Typed codebase, unit + integration tests, CI, lint, docs, ADRs |

## 3. Non-Goals (v1)

- Reviewing languages other than Python (the analyzer interface is extensible; only the Python analyzer ships in v1).
- Deep GitHub App integration (a webhook adapter is a documented extension point, not core).
- Multi-tenant auth/RBAC — single-team deployment assumed.
- Fine-tuning models. Learning happens via calibration, retrieval, and prompt-context — not weight updates.

## 4. Users & Core Flows

**Primary user:** an engineering team running Argus against their repository (CLI or HTTP API), whose reviewers accept/reject/edit findings.

1. **Index** — `argus index <repo>`: parse the repository, build the RAG index.
2. **Review** — `argus review <path|diff>` or `POST /reviews`: orchestrator runs AST analysis + specialist LLM agents, aggregates, dedupes, calibrates, ranks → returns a review report.
3. **Feedback** — `argus feedback <finding-id> --verdict accept|reject|edit` or `POST /feedback`: recorded in the memory store.
4. **Learn** — memory updates calibration scores, stores feedback exemplars, and (periodically) distills team guidelines; subsequent reviews consume all three.

## 5. Functional Requirements

- **FR1 — Static analysis (AST):** deterministic Python analyzer producing structured findings (complexity, code smells, dangerous patterns) with file/line evidence; results are both standalone findings and grounding facts for LLM agents.
- **FR2 — Multi-agent LLM review:** orchestrator dispatches to specialist agents (security, correctness, maintainability at minimum). Each agent has its own versioned prompt file and model config.
- **FR2a — LLM provider independence:** all model access goes through a single `LLMClient` protocol. Adapters ship for **Google Gemini** (primary live-test provider, free tier), **Anthropic Claude**, **any OpenAI-compatible endpoint** (OpenAI, Ollama, vLLM, LM Studio — covering on-device LLMs), and a **deterministic fake** (tests/CI/demo). The provider is selected purely by configuration; no code outside the LLM layer references a specific vendor. Structured outputs are schema-validated at the Argus layer with a bounded repair-retry, so the system tolerates providers with weak native JSON-schema support.
- **FR3 — RAG retrieval:** symbol-aware chunking of the target repo; local embedding model (no API dependency); vector store queryable by the context builder to ground agent prompts with related code and past decisions.
- **FR4 — Feedback memory & learning:** persist feedback events; per-(agent, category) Bayesian calibration governs ranking/suppression; similar past feedback is retrieved into agent prompts as exemplars; guideline distillation summarizes recurring feedback into prompt-injected team rules.
- **FR5 — A2A contracts:** all inter-agent messages are versioned Pydantic models (`ReviewTask`, `AgentReport`, `Finding`, `FeedbackEvent`, …) with a transport abstraction so agents run in-process (dev) or as scaled workers (deploy) unchanged.
- **FR6 — Interfaces:** FastAPI HTTP API + Typer CLI; both drive the same orchestrator.
- **FR7 — Deployment:** Dockerfile (lean, multi-stage), docker-compose for the full stack, GitHub Actions CI, documented cloud deployment path.

## 6. Non-Functional Requirements

- **Determinism for tests:** offline mode is fully deterministic (fake LLM keyed on prompt content, hash-based embedding fallback available).
- **Lean images:** no multi-GB ML dependencies in the default image.
- **Observability:** structured logging; per-review token/cost accounting in real mode.
- **Config:** 12-factor via environment variables (`pydantic-settings`); no secrets in code.

## 7. Demonstrating Learning (G2 acceptance test)

The repository ships a runnable demo (`make demo`) that:
1. Indexes a bundled sample project containing seeded issues.
2. Runs review #1 → shows findings.
3. Applies scripted feedback (rejects one category, accepts another).
4. Runs review #2 → shows the rejected category suppressed/downranked, calibration
   stats shifted, and exemplar/guideline context injected into agent prompts.
This runs offline and is asserted by an integration test.
