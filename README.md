# Argus — AI Code Review That Learns From Your Team

**Multi-agent code review** combining LLM specialist reviewers grounded by **RAG retrieval**
and **cross-file call-site analysis**, a **verification pass that kills false positives before
you see them**, deterministic **AST static analysis** where the language allows it, and a
**stateful memory that learns from reviewer feedback** — so suggestions measurably improve
over time instead of repeating what your team already rejected.

**Polyglot:** 19 languages plus Dockerfiles, Terraform and YAML. Reviewers read source, not
syntax trees, so a language needs no analyzer to be reviewed — Python additionally gets free
deterministic findings from the built-in AST engine.

Built for how review actually happens: **diff-scoped PR reviews** (`--diff-base origin/main`),
**Markdown output** ready to paste as a PR comment, **SARIF** for GitHub code scanning, and a
`--fail-on` severity gate for CI.

Provider-independent by design: run it on **Gemini** (free tier), **Claude**, or **any
OpenAI-compatible endpoint** (OpenAI, **Ollama**/vLLM/LM Studio for on-device models). A
deterministic **fake** client backs the test suite and the demo, so CI and the walkthrough
below need no key — that is test infrastructure, not the product.

```
CLI / FastAPI ──▶ Orchestrator ──▶ ┌ static-analysis (AST, 15 rules, Python) ┐   aggregate
   (--diff-base   │                 ├ security        (LLM, any language)    │──▶ dedupe
    scopes to     │                 ├ correctness     (LLM, any language)    │   verify ◀── full-file
    changed       │                 └ maintainability (LLM, any language)    ┘   calibrate   FP filter
    lines)        │                     ▲        ▲          ▲                    rank        (ADR-0007)
                  │              RAG context  memory   call sites of the         suppress
                  ▼              (Chroma +    context  symbols under review
             ReviewReport         hybrid BM25)         ("who breaks if this
             │        │                                 changes?")
             │        └──▶ terminal | Markdown (PR comment) | SARIF | JSON | --fail-on gate
             │
        feedback (accept/reject/edit) ──▶ Beta-Bernoulli calibration + exemplar
                                          store + guideline distillation ──▶ next run

  every LLM call goes through a persistent response cache keyed on the whole request
```

## The 60-second proof — watch it learn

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

## Languages

Every stage — discovery, diff scoping, chunking, retrieval, the investigation toolbox —
consults one registry (`src/argus/languages.py`). Reviewing a language needs nothing but an
entry there, because the reviewer agents read source.

| | |
|---|---|
| **Reviewed** | Python, JavaScript, TypeScript, Go, Java, Kotlin, Rust, Ruby, PHP, C#, C, C++, Swift, Scala, Shell, SQL, Terraform, Dockerfile, YAML |
| **Plus deterministic AST findings** | Python (15 rules) |

Adding an analyzer for another language means implementing `LanguageAnalyzer` and calling
`register_analyzer` — the rest of the pipeline is already language-neutral. Narrow a run with
`ARGUS_LANGUAGES=python,go`; an unknown id fails loudly rather than silently reviewing nothing.

## Cross-file impact — "who breaks if this changes?"

The question a single-file view can never answer. Before dispatching a batch, Argus finds the
symbols defined in the files under review and locates their references across the rest of the
repository, then puts the evidence in the prompt:

```
## Callers of the code under review
`authenticate` (core/auth.py) — 2 reference(s) elsewhere:
  - web/views.py:4 in `login_view`: token = authenticate(request.user, request.password)
  - web/api.py:4 in `api_login`: return authenticate(payload["u"], payload["p"])
```

Definitions come from the deterministic analyzer where one exists; references are found
textually, which is what makes it work in every language on day one and across language
boundaries. Some matches will be unrelated same-named calls — the prompt says so, and the
agent is told to check. Over-reporting a call is cheap; missing the one caller that breaks is
not. Everything is budgeted (`ARGUS_IMPACT_MAX_TOTAL_SITES`, default 40) because it costs
prompt tokens on every review, and a failure here never fails the review.

## The response cache

Every finding costs a model call, and free tiers are budgeted in *requests*. Re-reviewing a
branch after touching one file, retrying a CI job, or iterating on one agent's prompt would
otherwise re-ask questions already answered. Argus caches raw completions in SQLite, keyed on
the entire request — provider, model, system prompt, user prompt, response schema, token
budget — so a hit is only ever returned for a byte-identical question, and editing code,
bumping a prompt version or switching models misses by construction.

```bash
argus cache                  # entries, age, location
argus cache --clear
argus review . --no-cache    # force a fresh answer
```

Cached calls are reported separately in the run stats (`Calls: 7 (5 cached)`), so the saving is
visible. Cache I/O never fails a review — an error degrades to a normal API call.

## Per-repository policy (`.argus.yaml`)

Environment variables belong to whoever *runs* Argus. `.argus.yaml` belongs to the team whose
code is being reviewed: it lives in their repository, is reviewed like any other change, and
travels with the code.

```yaml
# .argus.yaml
ignore:
  - migrations/**          # bare names, globs and prefixes all work
  - "*.min.js"

languages: [python, typescript]

rules:
  ARG-CX-003: off          # we don't care about argument counts
  ARG-SEC-003: critical    # weak hashes are a release blocker here

agents: [security, correctness]

guidelines: |
  All DB access goes through the repository layer in app/repo.py.
  Never log user PII.
```

`guidelines` is the lever that matters most: a team's conventions cannot be inferred from
their code, only stated, and this text is injected into every agent prompt. Stated guidelines
are placed *before* the ones distilled from feedback — the team's own words are deliberate,
distilled ones are inferred and can be stale.

Ignored paths are excluded from indexing too, so an excluded file can never come back as
retrieved "related code". An explicit `--agent` on the command line overrides the policy: the
operator is standing right there. A malformed policy **fails the review** rather than being
skipped — a file that silently does nothing is worse than no file, because the team believes
it is in effect.

## Measuring quality (`argus eval`)

Every claim that Argus is getting better should be a number, not an assertion. The corpus in
[evals/corpus](evals/corpus) states, per case, what a competent reviewer **must find** and what
it **must not flag**:

```bash
argus eval                                  # whole corpus, current provider
argus eval --case typescript-async-bugs     # one case
argus eval --extras                         # also list findings the corpus doesn't mention
argus eval --min-recall 0.8 --max-fp 0      # CI gate; exits 1 on regression
```

```
PASS python-ast-rules  4/4 found
FAIL typescript-async-bugs  0/2 found
       missed: fetchOrder is not awaited, so order.total is undefined on a Promise

│ Recall (issues found)           │ 29%  (4/14) │
│ False positives (traps tripped) │           0 │
│ Precision (of scored findings)  │        100% │
```

Two claim types, because they fail differently — a miss means the reviewer isn't a safety net,
a false positive means nobody reads it at all. Anything else reported is listed as an *extra*
and **not** scored: a good reviewer finds real issues nobody wrote down, and counting those
against it would reward silence. Triage an extra by promoting it into `expect` or
`must_not_flag` — that's how the corpus grows.

Only *visible* findings count; anything Argus suppressed scores as a miss, because the user
never saw it. Each case runs in its own repo, data directory and index, so no case can be
flattered by another's learned memory.

Run it against a real provider — the `fake` client exists to make the test suite reproducible,
not to answer questions about quality. It scored 29% recall above precisely because it only
exercises the deterministic AST rules. The harness has already paid for itself: it caught
`hashlib.md5(data, usedforsecurity=False)` being flagged as a weak hash, a false positive on
code that had explicitly done the right thing.

## Agentic investigation (ADR-0008)

Agents don't just judge the context they're handed — they can **pull** the context they
need. Any reviewer or verifier response may request read-only lookups (`read_file`,
`grep`, `search_code`, `list_files`); Argus executes them against a sandboxed toolbox and
feeds the results back for another round. That's how the verifier checks a call site in
*another file* before rejecting a finding, and how a reviewer reads a called function's
definition before flagging it.

It's engineered for the free-only constraint: investigation rides on the structured
output every provider already produces (no native function calling → identical behaviour
on Gemini free tier, GitHub Models, Ollama, and the offline fake), a response that needs
no investigation costs **exactly one call**, and budgets are hard-capped
(`ARGUS_AGENT_MAX_ROUNDS`, `ARGUS_AGENT_MAX_REQUESTS_PER_ROUND`, plus a process-wide
`ARGUS_LLM_RPM` throttle for request-budgeted free tiers). The verifier investigates by
default; reviewers opt in with `ARGUS_AGENTIC_REVIEW=true` (they fan out 3×).

## How the precision works (ADR-0007)

Learning handles findings the team *doesn't want*; the **verification pass** handles findings
that are simply *wrong* — the thing that makes or breaks trust in an AI reviewer, and it works
from run one, before any feedback exists. Every LLM finding that survives dedup is re-judged by
a verifier agent that sees the **entire file** it cites (the first pass may have seen only a
batch) and answers: does this issue actually manifest, or is it already guarded, a misreading,
unreachable, or a linter-level nitpick? Rejections and low-confidence confirmations move to the
suppressed appendix with the verifier's evidence; confirmed findings adopt its calibrated
confidence for ranking. The pass **fails open** (an unverifiable finding is still reported) and
AST findings skip it entirely — they're deterministic. This mirrors the
independent-confidence-scoring design behind the lowest-false-positive production reviewers.

## Usage

```bash
argus index path/to/repo                 # build the RAG index
argus review path/to/repo                # ranked, verified, calibrated multi-agent review
argus feedback <repo> <fingerprint> --verdict reject --note "false positive"
argus stats <repo>                       # learned acceptance per category
argus distill <repo>                     # feedback -> team guidelines (LLM pass)
argus reset <repo> --yes                 # erase learned memory + index
```

### Review a pull request / gate CI

```bash
argus review . \
  --diff-base origin/main \      # review only changed files, report only changed lines
  --markdown review.md \         # PR-comment-ready Markdown ('-' for stdout)
  --sarif argus.sarif \          # GitHub code scanning / any SARIF viewer
  --fail-on high                 # exit 1 if a high/critical finding remains
```

Findings outside the diff are counted but not reported; pre-existing issues never spam a PR.
A ready-to-copy GitHub Actions workflow (review + PR comment + SARIF upload) is in
[examples/github-pr-review.yml](examples/github-pr-review.yml). `--no-verify` skips the
verification pass; `--no-cache` forces fresh model calls; `--json` emits the full report.

Or over HTTP (`make api`, then):

```bash
curl -X POST localhost:8000/index -d '{"repo_path": "examples/sample_project"}' -H 'content-type: application/json'
curl -X POST localhost:8000/reviews -d '{"repo_path": "examples/sample_project"}' -H 'content-type: application/json'
curl localhost:8000/reviews/<run_id>
curl -X POST localhost:8000/findings/<fingerprint>/feedback \
     -d '{"repo_id": "sample_project", "verdict": "reject"}' -H 'content-type: application/json'
curl localhost:8000/memory/sample_project/stats
curl localhost:8000/reviews/<run_id>/sarif       # SARIF 2.1.0
curl localhost:8000/reviews/<run_id>/markdown    # PR-comment Markdown
```

Exposing the API beyond localhost? Set `ARGUS_API_TOKEN` (bearer auth on everything except
`/healthz`) and `ARGUS_ALLOWED_REPO_ROOTS` (comma-separated directories the API may read).

## Choosing an LLM provider — free forever

Set `ARGUS_LLM_PROVIDER` — nothing else changes (ADR-0005). Every row below has a
genuinely free path; free tiers are *request*-budgeted, so set `ARGUS_LLM_RPM` to stay
under the cap instead of burning retries:

| Provider | Setup | Free quota / notes |
|---|---|---|
| `fake` *(default)* | Nothing. Deterministic; powers tests/CI/demo. | Unlimited |
| `openai_compat` + **Ollama** (or vLLM/LM Studio) | `ARGUS_OPENAI_BASE_URL=http://localhost:11434/v1` + `ARGUS_OPENAI_MODEL=qwen2.5-coder` | Unlimited, fully local |
| `gemini` | `GEMINI_API_KEY=...` ([free key, no card](https://aistudio.google.com/apikey)); default model `gemini-flash-latest` | ~10 RPM / 250 req/day — set `ARGUS_LLM_RPM=8` |
| `openai_compat` + **GitHub Models** | `ARGUS_OPENAI_BASE_URL=https://models.github.ai/inference`, `ARGUS_OPENAI_API_KEY=<GitHub PAT>`, `ARGUS_OPENAI_MODEL=openai/gpt-4o-mini` | Free for any GitHub account; in Actions the built-in `GITHUB_TOKEN` works (`models: read` permission) — set `ARGUS_LLM_RPM=10` |
| `openai_compat` + **Groq / Cerebras / OpenRouter free models** | point `ARGUS_OPENAI_BASE_URL` at their endpoint | Generous free tiers, varies |
| `anthropic` | `ANTHROPIC_API_KEY=...`; model via `ARGUS_ANTHROPIC_MODEL` (default `claude-opus-4-8`) | Paid — optional, never required |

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
make test      # 339 deterministic tests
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
                + persistent response cache keyed on the whole request
  languages.py  the language registry every stage consults
  analysis/     analyzer registry + contract; Python AST engine (facts, metrics,
                15 rules); cross-file impact (callers of reviewed symbols)
  rag/          symbol chunker, embedders, Chroma store, hybrid retriever
  memory/       feedback ledger, Beta-Bernoulli calibration, exemplars, distillation
  agents/       prompt registry, reviewer agents, verification pass, orchestrator,
                agentic investigation loop + sandboxed read-only toolbox
  transport/    in-process + arq/Redis per-role dispatch
  api/ cli.py   FastAPI gateway (bearer auth + repo-root allowlist) and Typer CLI
  policy.py     .argus.yaml — per-repo ignores, rule overrides, team guidelines
  diff.py       git-diff scoping (--diff-base): changed files + changed lines
  sarif.py      SARIF 2.1.0 export with suppression records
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
