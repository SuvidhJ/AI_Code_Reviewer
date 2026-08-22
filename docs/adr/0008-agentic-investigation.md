# ADR-0008: Agentic investigation via structured-output rounds, budgeted for free tiers

**Status:** Accepted · **Date:** 2026-07-19

## Context

Reviewers and the verifier judged code from *pushed* context (the batch, retrieved
chunks, memory). The best production reviewers instead let the model *pull* what it
needs — read a called function's definition, grep for who validates a value — which
is what catches cross-file bugs and kills cross-file false positives.

Argus has a hard constraint the commercial tools don't: **it must run entirely on
free providers.** That rules out two easy designs:

1. **Native function calling** — support is inconsistent across the free surface
   (Gemini free tier: yes; many Ollama/LM Studio models: partial or wonky; the
   deterministic fake: n/a). A native-tools code path per provider breaks ADR-0005.
2. **Unbounded agent loops** — free tiers are *request-budgeted*, not just
   token-budgeted. Current free quotas: Gemini 2.5 Flash ≈ 10 requests/min and
   250/day; GitHub Models ≈ 10–15 req/min and 50–150/day; only local runtimes
   (Ollama/vLLM) are unlimited. A loop that "thinks in tool calls" burns a day's
   quota on one PR.

## Decision

**Investigation happens through the structured output agents already produce.**
Every agent response schema carries an optional `requests: list[ToolRequest]`.
If it's non-empty, the orchestrating loop executes the requests against a
sandboxed, read-only toolbox, appends the results to the prompt, and asks again
— up to a hard round budget. No native function calling, no per-provider code:
it works identically on Gemini free, GitHub Models, Ollama, Anthropic, and the
offline fake, and reuses the existing structured-output validation/repair layer.

**Toolbox** (`agents/toolbox.py`) — four tools, all read-only, all bounded:
`read_file` (line-windowed, 200-line cap), `grep` (regex over the repo's Python
files, 40-match cap), `search_code` (the hybrid RAG retriever when an index
exists; degrades to a "use grep" hint), `list_files`. Paths are resolved and
must stay under the repo root; results are truncated; tool errors are returned
as messages to the model, never raised.

**Free-tier budget discipline:**

- **Zero marginal cost by default** — a response with empty `requests` costs
  exactly one call, same as before this ADR. Rounds only happen on demand.
- `ARGUS_AGENT_MAX_ROUNDS` (default 2) and `ARGUS_AGENT_MAX_REQUESTS_PER_ROUND`
  (default 4) cap the loop; on budget exhaustion the model's best-effort output
  is used as-is.
- `ARGUS_LLM_RPM` — a process-wide, thread-safe sliding-window limiter shared by
  every client call (agents fan out concurrently). Set ≈8 for Gemini free, ≈10
  for GitHub Models, 0 (off) for local runtimes.
- The **verifier** is agentic by default (`ARGUS_AGENTIC_VERIFY=true`) — it runs
  once per flagged file, so the extra calls are few and precision gains are
  direct. **Reviewers** are opt-in (`ARGUS_AGENTIC_REVIEW`) because they fan out
  3× per batch.

`AgentTask` gained `repo_root`/`agentic` so queue workers (ADR-0001) build their
own toolbox against their own checkout — the A2A contract stays the only
coupling.

The fake provider scripts the loop deterministically: a `# argus: investigate
<path>` marker in reviewed code makes it request `read_file(<path>)` on round
one and answer on round two — so the full loop (request → tool → evidence-fed
re-ask) is exercised in offline CI.

## The free-provider matrix this is designed for

| Provider | Cost | Quota shape | Argus setting |
|---|---|---|---|
| `fake` | free | none | default; CI/tests/demo |
| Ollama / vLLM / LM Studio | free, local | none | `openai_compat`, `ARGUS_LLM_RPM=0` |
| Gemini API free tier | free | ~10 RPM / 250 RPD | `gemini`, `ARGUS_LLM_RPM=8` |
| GitHub Models | free (any GitHub account; `GITHUB_TOKEN` works in Actions) | 10–15 RPM / 50–150 RPD | `openai_compat` + `ARGUS_OPENAI_BASE_URL=https://models.github.ai/inference` |
| Groq / Cerebras / OpenRouter free models | free tiers | varies | `openai_compat` |

## Consequences

- Cross-file context on demand without breaking provider independence or free
  budgets; worst case per verification call is `1 + max_rounds` requests.
- One extra round-trip of latency per investigation round.
- The model must *ask* well; the tools section teaches usage with examples, and
  the round counter in the prompt pressures convergence.
- `requests` appears in every provider's output schema even when agentic mode is
  off; the loop simply ignores it then.
