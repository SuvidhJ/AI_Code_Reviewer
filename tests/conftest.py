"""Shared fixtures: everything offline and deterministic (fake LLM, hash embedder)."""

from __future__ import annotations

from pathlib import Path

import pytest

from argus.config import Settings
from argus.rag.embeddings import HashingEmbedder
from argus.rag.store import InMemoryVectorStore
from argus.service import ArgusService

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PROJECT = REPO_ROOT / "examples" / "sample_project"

# Provider credentials Settings will pick up from the ambient environment.
_PROVIDER_ENV = (
    "ARGUS_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "ARGUS_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY",
    "ARGUS_OPENAI_API_KEY", "OPENAI_API_KEY",
    "ARGUS_LLM_PROVIDER", "ARGUS_LLM_RPM", "ARGUS_LLM_CACHE",
    "ARGUS_DATA_DIR", "ARGUS_LANGUAGES",
)


@pytest.fixture(autouse=True)
def hermetic_settings(monkeypatch):
    """Keep Settings out of the developer's environment.

    ``Settings`` reads ``.env`` and unprefixed provider keys by design, which is
    right for the application and wrong for its tests: with a real ``.env``
    present the suite silently changes behaviour, and a test asserting "no API
    key configured" passes or fails depending on whose machine it runs on.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for var in _PROVIDER_ENV:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def offline_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="fake",
        embedder="hash",
        data_dir=tmp_path / "data",
        db_url=f"sqlite:///{tmp_path / 'test.db'}",
        distill_every_n_events=0,  # tests trigger distillation explicitly
    )


@pytest.fixture
def service(offline_settings: Settings) -> ArgusService:
    return ArgusService(
        settings=offline_settings,
        vector_store=InMemoryVectorStore(),
        embedder=HashingEmbedder(),
    )
