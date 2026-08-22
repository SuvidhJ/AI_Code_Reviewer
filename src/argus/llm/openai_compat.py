"""OpenAI-compatible adapter — one door to many runtimes.

Anything that speaks the OpenAI chat-completions dialect works here: OpenAI
itself, and on-device/self-hosted runtimes (Ollama, vLLM, LM Studio, llama.cpp
server). Structured output is steered via ``response_format: json_object`` plus
schema instructions in the prompt — the lowest common denominator across local
runtimes — and the base layer's validation/repair makes it reliable.
"""

from __future__ import annotations

import httpx

from ..schemas.llm import LLMRequest
from ..schemas.review import LLMUsage
from .base import BaseLLMClient, LLMError, LLMRateLimitError, schema_instructions
from .cache import ResponseCache


class OpenAICompatClient(BaseLLMClient):
    provider = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str = "none",
        model: str = "llama3.1",
        retries: int = 3,
        timeout: float = 180.0,
        http_client: httpx.Client | None = None,
        rpm: int = 0,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(retries=retries, rpm=rpm, cache=cache)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._http = http_client or httpx.Client(
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )

    def _complete_text(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        user = user_override or request.user
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": f"{user}\n\n{schema_instructions(request.response_model)}"},
            ],
            "max_tokens": request.max_output_tokens,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = self._http.post(f"{self.base_url}/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"openai_compat: cannot reach {self.base_url}: {exc}") from exc

        if resp.status_code == 429:
            raise LLMRateLimitError(resp.text[:300])
        if resp.status_code == 400 and "response_format" in resp.text:
            # Runtime doesn't support response_format — retry without it; the
            # prompt-side schema instructions still apply.
            payload.pop("response_format")
            resp = self._http.post(f"{self.base_url}/chat/completions", json=payload)
        if resp.status_code >= 500:
            raise LLMRateLimitError(resp.text[:300])  # retryable
        if resp.status_code != 200:
            raise LLMError(f"openai_compat HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        text = data["choices"][0]["message"]["content"] or ""
        u = data.get("usage") or {}
        usage = LLMUsage(
            provider=self.provider,
            model_id=data.get("model", self.model),
            input_tokens=u.get("prompt_tokens", 0),
            output_tokens=u.get("completion_tokens", 0),
            calls=1,
        )
        return text, usage
