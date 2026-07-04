"""Prompt registry: versioned files, per-role loading."""

import pytest

from argus.agents.prompts import PromptNotFoundError, PromptRegistry
from tests.conftest import REPO_ROOT


def test_all_builtin_roles_have_v1_prompts():
    registry = PromptRegistry(REPO_ROOT / "prompts")
    for role in ("security", "correctness", "maintainability"):
        text = registry.get(role, "v1")
        assert role in text.splitlines()[0].lower()  # first line names the role
        assert len(text) > 200


def test_missing_version_raises():
    registry = PromptRegistry(REPO_ROOT / "prompts")
    with pytest.raises(PromptNotFoundError):
        registry.get("security", "v999")


def test_prompt_iteration_via_new_file(tmp_path):
    (tmp_path / "security.v1.md").write_text("security reviewer v1")
    (tmp_path / "security.v2.md").write_text("security reviewer v2 — stricter")
    registry = PromptRegistry(tmp_path)
    assert registry.get("security", "v2").endswith("stricter")
    assert registry.available_versions("security") == ["v1", "v2"]
