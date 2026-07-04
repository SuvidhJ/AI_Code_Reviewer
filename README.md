# Argus — AI Code Review That Learns From Your Team

**Multi-agent code review** combining deterministic **AST static analysis**, LLM specialist
reviewers grounded by **RAG retrieval**, and a **stateful memory that learns from reviewer
feedback** — so suggestions measurably improve over time instead of repeating what your team
already rejected.

Provider-independent by design: run it on **Gemini** (free tier), **Claude**, **any
OpenAI-compatible endpoint** (OpenAI, **Ollama**/vLLM/LM Studio for on-device models), or the
built-in deterministic **fake** — the entire pipeline, tests, and demo run with **zero API keys**.

```
CLI / FastAPI ──▶ Orchestrator ──▶ ┌ static-analysis (AST engine, 16 rules) ┐
                  │                 ├ security        (LLM)                  │──▶ aggregate
                  │                 ├ correctness     (LLM)                  │    dedupe
                  │                 └ maintainability (LLM)                  ┘    calibrate
                  │                        ▲            ▲                         rank
                  │                 RAG context   memory context                  suppress
                  ▼                 (Chroma +     (exemplars, priors,
             ReviewReport            hybrid BM25)  guidelines)
                  │
        feedback (accept/reject/edit) ──▶ Beta-Bernoulli calibration + exemplar
                                          store + guideline distillation ──▶ next run
```

## The 60-second proof (no keys required)

```bash
make install          # or: pip install -e '.[dev]'
make demo             # index → review → scripted feedback → re-review
```

The demo reviews a seeded sample project twice. Between runs, the "team" rejects all
maintainability findings and accepts all security findings. Run #2 shows — deterministically,
asserted in CI:

- rejected findings **suppressed** (with explainable reasons: *"acceptance upper bound 0.28 <
  0.30 after 6 observations"*),
- security findings **ranked higher** (category acceptance 0.75 → 0.85),
- brand-new findings in the rejected category **inherit the learned skepticism** via
  hierarchical backoff — no direct feedback needed.

## How the learning works (ADR-0004)

Three stacked mechanisms, all driven by accept/reject/edit feedback on finding fingerprints
(stable across reformatting/line shifts — hash of rule, file, symbol, and normalized code):

| Mechanism | What it changes | How |
|---|---|---|
| **Beta-Bernoulli calibration** | Ranking + suppression | Acceptance posteriors per key with hierarchical backoff (fingerprint → rule → category+agent → category) and pseudo-count shrinkage (τ=5). `rank = severity × acceptance × confidence`; suppression needs n≥5 *and* a low 90% credible bound — cold start can never suppress. |
| **Exemplar retrieval** | The LLM itself | Feedback events are embedded; the top-3 similar past decisions are injected into agent prompts as *prior team decisions*. |
| **Guideline distillation** | The LLM itself | An LLM pass compresses accumulated feedback into versioned team guidelines injected into every prompt. |

Suppressed findings are never silently dropped — they move to a report appendix with the reason.

## Usage

```bash
argus index path/to/repo                 # build the RAG index
argus review path/to/repo                # ranked, calibrated multi-agent review
argus feedback <repo> <fingerprint> --verdict reject --note "false positive"
argus stats <repo>                       # learned acceptance per category
argus distill <repo>                     # feedback -> team guidelines (LLM pass)
```

Or over HTTP (`make api`, then):

```bash
curl -X POST localhost:8000/index -d '{"repo_path": "examples/sample_project"}' -H 'content-type: application/json'
curl -X POST localhost:8000/reviews -d '{"repo_path": "examples/sample_project"}' -H 'content-type: application/json'
curl localhost:8000/reviews/<run_id>
curl -X POST localhost:8000/findings/<fingerprint>/feedback \
     -d '{"repo_id": "sample_project", "verdict": "reject"}' -H 'content-type: application/json'
curl localhost:8000/memory/sample_project/stats
```

## Choosing an LLM provider

Set `ARGUS_LLM_PROVIDER` — nothing else changes (ADR-0005):

| Provider | Setup |
|---|---|
| `fake` *(default)* | Nothing. Deterministic; powers tests/CI/demo. |
| `gemini` | `GEMINI_API_KEY=...` ([free key](https://aistudio.google.com/apikey)); model via `ARGUS_GEMINI_MODEL` (default `gemini-2.5-flash`) |
| `anthropic` | `ANTHROPIC_API_KEY=...`; model via `ARGUS_ANTHROPIC_MODEL` (default `claude-opus-4-8`) |
| `openai_compat` | `ARGUS_OPENAI_BASE_URL` (default Ollama: `http://localhost:11434/v1`) + `ARGUS_OPENAI_MODEL` — covers OpenAI, Ollama, vLLM, LM Studio |

Structured outputs are validated against Pydantic schemas at the Argus layer with one
repair retry, so weaker providers degrade gracefully. Vendor SDKs are optional extras:
`pip install 'argus-review[gemini]'` / `'argus-review[anthropic]'`.

Example — live review with Gemini:

```bash
export ARGUS_LLM_PROVIDER=gemini GEMINI_API_KEY=your-key
argus review path/to/repo
```

## Running the full stack (Docker)

```bash
docker compose up --build                     # api + 3 role workers + redis
docker compose up --scale worker-security=3   # scale exactly one agent
```

Agents communicate through versioned Pydantic envelopes over per-role Redis queues (arq), so
*independent scaling per agent* is a compose flag, not a slogan (ADR-0001). The same agents run
in-process for the CLI/demo — zero infrastructure.

## Development

```bash
make install   # venv + editable install with dev extras
make test      # 101 deterministic tests, all offline
make lint      # ruff
```

Everything that talks to a network is behind a protocol with an offline implementation:
fake LLM, hash embedder, in-memory vector store. CI enforces the learning loop end-to-end
(`tests/test_learning_demo.py`).

## Project layout

```
src/argus/
  schemas/      A2A contracts — the only coupling between components
  llm/          provider-independent LLM layer (fake/gemini/anthropic/openai-compat)
  analysis/     AST engine: facts, metrics, 16 rules
  rag/          symbol chunker, embedders, Chroma store, hybrid retriever
  memory/       feedback ledger, Beta-Bernoulli calibration, exemplars, distillation
  agents/       prompt registry, reviewer agents, orchestrator
  transport/    in-process + arq/Redis per-role dispatch
  api/ cli.py   FastAPI gateway and Typer CLI
prompts/        versioned system prompts (<role>.<version>.md) — iterate without code changes
docs/           PRD, architecture, ADRs, deployment guide
```

## Documentation

- [PRD](docs/PRD.md) — goals, requirements, acceptance criteria
- [Architecture](docs/architecture.md) — system design and data flow
- [ADRs](docs/adr/) — every major decision with trade-offs
- [Deployment](docs/deployment.md) — compose, scaling, cloud paths

## License

MIT
