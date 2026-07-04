"""Application settings.

Everything is configurable via environment variables with the ``ARGUS_`` prefix
(e.g. ``ARGUS_LLM_PROVIDER=gemini``). Provider API keys also accept their
conventional unprefixed names (``GEMINI_API_KEY``, ``ANTHROPIC_API_KEY``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARGUS_", env_file=".env", extra="ignore")

    # --- storage -----------------------------------------------------------
    data_dir: Path = Path("data")
    db_url: str = ""  # empty -> sqlite:///{data_dir}/argus.db

    # --- LLM provider (ADR-0005) -------------------------------------------
    llm_provider: str = "fake"  # fake | gemini | anthropic | openai_compat
    llm_max_output_tokens: int = 4096
    llm_retries: int = 3  # retries on rate-limit / transient errors

    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("ARGUS_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    gemini_model: str = "gemini-2.5-flash"

    anthropic_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("ARGUS_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    )
    anthropic_model: str = "claude-opus-4-8"

    # OpenAI-compatible endpoint: OpenAI, Ollama, vLLM, LM Studio, ...
    openai_base_url: str = "http://localhost:11434/v1"  # Ollama default
    openai_api_key: str = Field(
        default="ollama",  # local runtimes accept any non-empty token
        validation_alias=AliasChoices("ARGUS_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_model: str = "llama3.1"

    # --- RAG (ADR-0003) ----------------------------------------------------
    embedder: str = "auto"  # auto | fastembed | hash
    chroma_url: str = ""  # empty -> embedded PersistentClient at {data_dir}/chroma
    retrieval_top_k: int = 8
    chunk_max_lines: int = 120
    context_char_budget: int = 12000  # per-agent retrieved-context budget

    # --- agents ------------------------------------------------------------
    enabled_agents: list[str] = ["security", "correctness", "maintainability"]
    prompt_version: str = "v1"  # default; per-agent override below
    prompt_versions: dict[str, str] = {}  # e.g. {"security": "v2"}
    prompts_dir: Path | None = None  # default: <repo>/prompts

    # --- memory / learning (ADR-0004) --------------------------------------
    exemplar_top_k: int = 3
    suppression_min_n: int = 5
    suppression_bound: float = 0.30
    fingerprint_reject_threshold: int = 2
    backoff_tau: float = 5.0
    distill_every_n_events: int = 25
    # (alpha, beta) cold-start priors per category
    category_priors: dict[str, tuple[float, float]] = {
        "security": (6.0, 2.0),
        "correctness": (5.0, 3.0),
        "maintainability": (3.0, 5.0),
        "performance": (3.0, 3.0),
        "style": (2.0, 4.0),
        "docs": (2.0, 4.0),
    }

    # --- transport / serving (ADR-0001, ADR-0006) --------------------------
    dispatcher: str = "local"  # local | arq
    redis_url: str = "redis://localhost:6379"
    worker_roles: str = ""  # comma-separated roles this worker consumes; empty = all enabled

    def sqlalchemy_url(self) -> str:
        if self.db_url:
            return self.db_url
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{self.data_dir / 'argus.db'}"

    def resolved_prompts_dir(self) -> Path:
        if self.prompts_dir is not None:
            return self.prompts_dir
        repo_relative = Path(__file__).resolve().parent.parent.parent / "prompts"
        if repo_relative.is_dir():
            return repo_relative  # editable install / source checkout
        return Path.cwd() / "prompts"  # container / installed-package layout

    def worker_role_list(self) -> list[str]:
        return [r.strip() for r in self.worker_roles.split(",") if r.strip()]

    def prompt_version_for(self, role: str) -> str:
        return self.prompt_versions.get(role, self.prompt_version)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Test helper: force re-read of environment on next get_settings()."""
    get_settings.cache_clear()
