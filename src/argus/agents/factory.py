"""Agent factory: build a reviewer agent for a role from settings.

Kept separate so both the local dispatcher and the arq worker construct agents
the same way (correct prompt version, shared or fresh LLM client).
"""

from __future__ import annotations

from ..config import Settings
from ..llm.base import BaseLLMClient
from ..llm.factory import create_llm_client
from .base import LLMReviewAgent
from .prompts import get_registry


class ReviewAgentFactory:
    def __init__(self, settings: Settings, client: BaseLLMClient | None = None) -> None:
        self.settings = settings
        self._client = client  # shared client (local mode); None -> lazily per worker
        self.registry = get_registry(str(settings.resolved_prompts_dir()))

    def client(self) -> BaseLLMClient:
        if self._client is None:
            self._client = create_llm_client(self.settings)
        return self._client

    def __call__(self, role: str) -> LLMReviewAgent:
        version = self.settings.prompt_version_for(role)
        system_prompt = self.registry.get(role, version)
        return LLMReviewAgent(
            role=role,
            system_prompt=system_prompt,
            client=self.client(),
            max_output_tokens=self.settings.llm_max_output_tokens,
            max_rounds=self.settings.agent_max_rounds,
            max_requests_per_round=self.settings.agent_max_requests_per_round,
            max_file_kb=self.settings.max_file_kb,
        )
