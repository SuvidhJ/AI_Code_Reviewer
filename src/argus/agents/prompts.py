"""Versioned prompt registry (ADR-0005).

Prompts live as ``<role>.<version>.md`` files so they can be iterated without
code changes and pinned per agent. The registry loads and caches them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


class PromptNotFoundError(FileNotFoundError):
    pass


class PromptRegistry:
    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = prompts_dir
        self._cache: dict[tuple[str, str], str] = {}

    def get(self, role: str, version: str) -> str:
        key = (role, version)
        if key not in self._cache:
            path = self.prompts_dir / f"{role}.{version}.md"
            if not path.exists():
                raise PromptNotFoundError(f"No prompt for role={role!r} version={version!r} at {path}")
            self._cache[key] = path.read_text(encoding="utf-8")
        return self._cache[key]

    def available_versions(self, role: str) -> list[str]:
        versions = []
        for p in self.prompts_dir.glob(f"{role}.*.md"):
            stem = p.stem  # role.version
            versions.append(stem.split(".", 1)[1])
        return sorted(versions)


@lru_cache(maxsize=8)
def get_registry(prompts_dir: str) -> PromptRegistry:
    return PromptRegistry(Path(prompts_dir))
