# ADR-0004: Feedback learning — calibration + exemplars + distillation

**Status:** Accepted · 2026-07-03

## Context
"Learns from reviewer feedback to improve suggestions over time" must be a concrete,
demonstrable mechanism — not a slogan. Weight updates (fine-tuning) are out of scope.

## Decision
Three stacked mechanisms over a feedback ledger (SQLite):
1. **Beta-Bernoulli calibration** per key with hierarchical backoff
   (fingerprint → rule_id → (category, agent) → global) and pseudo-count shrinkage
   (τ=5): accept `α+=1`, reject `β+=1`, edit `α+=0.7, β+=0.3`.
   `rank_score = severity_weight × acceptance_prob × confidence`.
   Suppress when direct n≥5 and the ~90% upper credible bound
   (normal approx `mean + 1.2816·sd`) < 0.30, or ≥2 rejections on the exact
   fingerprint. Suppressed findings move to a report appendix (never silently dropped).
   Cold start via shipped category priors; no suppression below n=5.
2. **Exemplar retrieval** — feedback events are embedded into a `feedback` collection;
   top-3 similar past decisions are injected into specialist prompts.
3. **Guideline distillation** — an LLM pass compresses accumulated feedback into a
   short versioned guidelines document injected into every prompt (on command or after
   every N events).

## Consequences
- Calibration is inspectable (one table of α/β counts) and unit-testable against
  closed-form math; the demo asserts exact suppression/ranking deltas in CI.
- Calibration alone cannot teach new checks — exemplars and guidelines cover the
  prompt-side steering; this division is deliberate.
- Normal-approximation credible bound avoids a scipy dependency; error is negligible
  for the counts involved and the constant is documented.
- Known v1 gaps (recorded, not solved): reviewer identity weighting, count decay for
  drift. Schema retains `author` and `created_at` to enable both later.
