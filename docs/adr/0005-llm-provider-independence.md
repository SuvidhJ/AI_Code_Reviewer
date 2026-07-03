# ADR-0005: LLM provider independence

**Status:** Accepted · 2026-07-03 (supersedes the initial Anthropic-default assumption)

## Context
The stakeholder will live-test with the free Gemini API, and the product must work
with any hosted API **or on-device LLM**. Tests/CI/demo must run with no key at all.

## Decision
A single `LLMClient` protocol (`complete_structured(LLMRequest) -> LLMResponse`) is
the only model access path. Adapters:

| Provider key | Tech | Notes |
|---|---|---|
| `fake` | none | deterministic outputs keyed on task content; default |
| `gemini` | `google-genai` | native `response_schema` structured output; default model `gemini-2.5-flash` (free tier) |
| `anthropic` | `anthropic` | `messages.parse`; default `claude-opus-4-8`; no sampling params sent |
| `openai_compat` | `httpx` | any OpenAI-compatible `base_url`: OpenAI, Ollama, vLLM, LM Studio → covers on-device |

Rules:
- Provider selected by `ARGUS_LLM_PROVIDER` (+ per-agent overrides); nothing outside
  `argus/llm/` imports a vendor SDK. Vendor SDKs are optional extras, imported lazily
  with actionable error messages.
- The base layer **always** validates responses against the Pydantic schema and
  performs one repair retry (validation errors fed back). Agent output schemas use
  only primitives/enums/lists for maximum cross-provider JSON-schema compatibility.
- Retry with backoff on rate-limit errors (free tiers are aggressive).

## Consequences
- Swapping providers (or running fully local via Ollama) is a config change.
- We own output validation rather than trusting provider-side schema enforcement,
  so weaker providers degrade gracefully instead of breaking the pipeline.
- Per-provider capability differences (e.g. sampling params) are absorbed inside
  adapters, never leaked into agent code.
