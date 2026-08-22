# Evaluation corpus

Run with `argus eval` (see the README section "Measuring quality"). Each case is a small
self-contained repository plus a statement of what a competent reviewer **must find**
(`expect`) and what it **must not flag** (`must_not_flag`).

## Last measured run

**2026-08-15 · `gemini-flash-latest` · defaults (verification on, agentic verify on)**

| Metric | Value |
|---|---|
| Recall | 71% (10/14) |
| False positives (traps tripped) | 1 |
| Precision (of scored findings) | 91% |
| F1 | 0.80 |
| Cases passed | 2/6 |

**This run is contaminated and the numbers are a floor, not a measurement.** Several agents
died with `rate limit persisted after 3 retries`; `typescript-async-bugs` scored 0/2 because
all three reviewers failed, not because the model missed the bugs. Two causes were found and
fixed after the run:

1. The RPM throttle was per-client, not process-wide, so the harness — which builds a service
   per case — handed every case a fresh, empty window to burst into.
2. The response cache was written into each case's isolated `data_dir` and destroyed with it,
   so every evaluation run re-bought every completion.

Both are fixed (`shared_limiter`, `llm_cache_dir`). The run has **not** been repeated yet.

## Pending — do this before quoting any quality number

- [ ] Re-run the full corpus with `ARGUS_LLM_RPM=4` and the shared limiter, confirm
      **zero** errored cases, and replace the table above.
- [ ] Triage the one tripped trap: a module-level `os.environ[...]` lookup in
      `false-positive-traps` was flagged as an import-time side effect. That is a defensible
      finding — the trap may be the thing that is wrong, as happened with
      `python-sql-injection` (see below).
- [ ] Triage the three extras; promote any that are genuinely correct into `expect`.

Re-running is cheap in quota but slow in wall-clock: at 4 RPM the corpus takes roughly 10-15
minutes. Cached answers make repeat runs nearly free (`argus cache` to inspect).

## Writing a case

Keep the two functions in a case identical apart from the one thing being measured. The
original `python-sql-injection` marked a whole "safe" function as `must_not_flag`, but that
function also leaked a database connection — a real reviewer correctly flagged the leak and
scored a false positive it had not earned. **A trap that a legitimate finding can trip
measures nothing.**

Anything reported that the corpus does not mention is an *extra*, and is deliberately not
scored: a good reviewer finds real issues nobody wrote down, and counting those against it
would reward silence. Triage extras with `argus eval --extras` and promote them.
