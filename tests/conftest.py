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
