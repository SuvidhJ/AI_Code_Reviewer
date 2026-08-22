# ADR-0007: A verification pass gates every LLM finding

**Status:** Accepted · **Date:** 2026-07-19

## Context

LLM reviewers optimise for coverage, and coverage without precision destroys the
product: public benchmarks of production reviewers show the trade starkly (tools
tuned for recall catch ~80%+ of seeded bugs but emit ~5× the false positives of
precision-tuned tools, and teams stop reading noisy reports entirely). The
highest-precision systems in production — notably Anthropic's code-review
pipeline, which reports a sub-1% incorrect-finding rate — get there the same
way: **an independent scoring/verification step with a confidence threshold**,
not better first-pass prompts. Research on LLM false-positive mitigation for
static analysis (LLM4FPM and successors) reaches the same conclusion: the
missing ingredient is *precise and complete code context* at judgment time.

Argus already had three precision mechanisms — deterministic AST rules,
cross-source dedup, and feedback-learned suppression — but nothing that checked
whether a *novel* LLM finding is actually true before the team ever sees it.
Calibration only helps after humans have voted.

## Decision

Add a **verification stage** between aggregation and calibration:

1. Every **LLM** finding that survives dedup (and diff scoping) is re-examined.
   AST findings are exempt — they are deterministic.
2. Findings are grouped by cited file; one structured-output call per file gives
   the verifier the **full file content** plus all candidates — the "precise and
   complete context" the first pass lacked, at file granularity.
3. The verifier returns, per candidate: `confirm`/`reject`, a calibrated
   confidence in [0, 1], and a one-line evidence-citing reason. It may not add
   findings.
4. Gate: `reject` → suppressed with the verifier's reason; `confirm` below
   `ARGUS_VERIFY_THRESHOLD` (default 0.5) → suppressed with the score; `confirm`
   above → the finding's confidence is **replaced** by the verifier's (it saw
   more context), which feeds the existing
   `rank = severity × acceptance × confidence`.
5. **Never silently drop:** verification-suppressed findings go to the report
   appendix alongside feedback-suppressed ones, reason attached, and are
   exported in SARIF with a `suppressions` entry.
6. **Fail open:** if the verifier call errors or skips a candidate, the finding
   passes through unverified. A pipeline failure must never eat a finding.
7. Config: `ARGUS_VERIFY_FINDINGS` (default on), `ARGUS_VERIFY_THRESHOLD`;
   prompt is versioned as `prompts/verifier.v1.md` like every other agent.

The fake provider implements the verifier deterministically: it confirms each
candidate at its original confidence (so every offline number is identical with
and without the pass) and rejects candidates whose flagged code carries the
`argus: fp` marker — giving tests and the demo a reproducible rejection path.

## Interaction with calibration (ADR-0004)

The two filters are complementary, not redundant:

| | Verification | Calibration |
|---|---|---|
| Evidence | The code itself, this run | Human verdicts, across runs |
| Catches | Findings that are *wrong* | Findings that are *unwanted* |
| Cold start | Fully effective on day one | Needs ≥5 observations |

Verification runs first so calibration learns from a cleaner stream.

## Consequences

- One extra LLM call per (file with LLM findings) per run — bounded, parallelised
  (thread pool), and usually cheaper than the review fan-out because only
  flagged files are re-read.
- Latency increases by roughly one model round-trip.
- A real issue can be wrongly rejected; the appendix + SARIF suppressions keep
  it auditable, and accepting it via feedback still teaches calibration.
- Reviewer agents can now be prompted for coverage ("report everything, a
  separate verification step filters") without flooding users — the
  recommended split for current Claude models.
