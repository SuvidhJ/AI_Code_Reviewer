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

from .languages import Language, resolve_languages


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARGUS_", env_file=".env", extra="ignore")

    # --- storage -----------------------------------------------------------
    data_dir: Path = Path("data")
    db_url: str = ""  # empty -> sqlite:///{data_dir}/argus.db

    # --- LLM provider (ADR-0005) -------------------------------------------
    llm_provider: str = "fake"  # fake | gemini | anthropic | openai_compat
    llm_max_output_tokens: int = 4096
    llm_retries: int = 3  # retries on rate-limit / transient errors

    # Persistent response cache. Free tiers are request-budgeted, so re-reviewing
    # a branch, retrying a CI job, or iterating on one agent's prompt should not
    # re-ask questions already answered. Keyed on the entire request, so any
    # change to the code, prompt, schema or model misses by construction.
    llm_cache: bool = True
    llm_cache_ttl_hours: int = 0  # 0 = entries never expire
    # Where the cache lives. Defaults to data_dir, but is separable so callers
    # that isolate data_dir per run (the evaluation harness gives every case its
    # own memory and index) can still share one cache — the key covers the whole
    # request, so sharing is always safe and is what makes re-runs free.
    llm_cache_dir: Path | None = None

    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("ARGUS_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    # Rolling alias rather than a pinned version: Google retires specific model
    # ids for new API keys (gemini-2.5-flash already 404s for keys issued after
    # its deprecation), so a pinned default silently breaks for new users.
    gemini_model: str = "gemini-flash-latest"
    # Thinking budget for Gemini "flash" models. Default 0 disables thinking so the
    # whole output budget goes to the JSON response (free-tier friendly; thinking
    # otherwise eats max_output_tokens and truncates structured output). Set -1 to
    # keep the provider default. Ignored for non-flash models.
    gemini_thinking_budget: int = 0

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
    max_file_kb: int = 400  # files larger than this are skipped (indexing and review)
    # Max characters of file content per agent task; bigger repos are reviewed in
    # multiple batches per agent so prompts never outgrow the model's context.
    task_char_budget: int = 120_000

    # --- agentic investigation (ADR-0008) ----------------------------------
    # Agents may request read-only repo lookups (read_file/grep/search_code/
    # list_files) via their structured output and get results fed back.
    agentic_verify: bool = True  # the verifier can investigate (default on)
    agentic_review: bool = False  # reviewers too (off by default: 3x fan-out)
    agent_max_rounds: int = 2  # investigation rounds per call (0 = single shot)
    agent_max_requests_per_round: int = 4
    # Global requests-per-minute throttle shared by every LLM call in this
    # process (0 = off). Free tiers are request-budgeted — set ~8 for the
    # Gemini free tier (10 RPM cap) or ~10 for GitHub Models.
    llm_rpm: int = 0

    # --- verification (ADR-0007) -------------------------------------------
    # Second-pass false-positive filter: every LLM finding is re-examined
    # against the full file it cites before it may appear in the report.
    verify_findings: bool = True
    # Confirmed findings below this calibrated confidence are suppressed
    # (moved to the report appendix with the verifier's reason).
    verify_threshold: float = 0.5

    # --- languages -----------------------------------------------------------
    # Which languages to review. Empty = every language in the registry
    # (argus.languages). Deterministic AST analysis exists for Python only;
    # every other language is reviewed by the LLM agents, which is the majority
    # of the signal anyway.
    languages: list[str] = []

    # --- cross-file impact ---------------------------------------------------
    # Show agents who calls the symbols under review, so they can judge whether
    # a change breaks its callers — the question a single-file view can't answer.
    impact_analysis: bool = True
    impact_max_symbols: int = 25
    impact_max_sites_per_symbol: int = 5
    impact_max_total_sites: int = 40  # hard cap on prompt cost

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

    # --- API hardening -------------------------------------------------------
    # Bearer token required on every endpoint except /healthz when set.
    api_token: str = ""
    # Comma-separated directories the API may index/review; empty = unrestricted
    # (fine for local use; set it whenever the API is reachable by others).
    allowed_repo_roots: str = ""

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

    def allowed_repo_root_list(self) -> list[Path]:
        return [Path(r.strip()).resolve() for r in self.allowed_repo_roots.split(",") if r.strip()]

    def prompt_version_for(self, role: str) -> str:
        return self.prompt_versions.get(role, self.prompt_version)

    def review_languages(self) -> tuple[Language, ...]:
        """Registry entries for the configured languages (raises on a typo)."""
        return resolve_languages(self.languages)

    def llm_cache_path(self) -> Path:
        return (self.llm_cache_dir or self.data_dir) / "llm_cache.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Test helper: force re-read of environment on next get_settings()."""
    get_settings.cache_clear()
