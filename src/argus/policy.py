"""Per-repository policy: ``.argus.yaml`` in the repository under review.

Configuration in the environment belongs to whoever *runs* Argus. This file
belongs to the team whose code is being reviewed, lives in their repository,
and is reviewed like any other change. That distinction matters: "don't review
`migrations/`", "we don't care about ARG-BUG-002", and "we always use the
repository pattern for DB access" are facts about a codebase, not about a
deployment, and they should travel with the code.

Four levers, in increasing order of power:

* ``ignore``   — glob patterns whose files are never read.
* ``languages``— narrow which languages are reviewed at all.
* ``rules``    — disable a deterministic rule, or change its severity.
* ``guidelines``— free text injected into every agent prompt. This is the one
  that steers the LLM, and the whole reason the file is worth having: a team's
  conventions cannot be inferred from their code, only stated.

A malformed policy raises rather than being ignored. A file that silently does
nothing is worse than no file, because the team believes it is in effect.
"""

from __future__ import annotations

import fnmatch
import logging
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from .languages import Language, resolve_languages
from .schemas.common import Severity

log = logging.getLogger(__name__)

POLICY_FILENAMES = (".argus.yaml", ".argus.yml")


class RuleOverride(BaseModel):
    enabled: bool = True
    severity: Severity | None = None


class PolicyError(ValueError):
    """The repository's .argus.yaml could not be used."""


class RepoPolicy(BaseModel):
    """Review policy declared by the repository under review."""

    ignore: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    rules: dict[str, RuleOverride] = Field(default_factory=dict)
    agents: list[str] = Field(default_factory=list)
    guidelines: str = ""

    @field_validator("rules", mode="before")
    @classmethod
    def _coerce_rules(cls, value):
        """Accept the shorthands a human will actually write.

        ``ARG-BUG-002: off`` and ``ARG-CX-001: {severity: low}`` are both far
        more natural than spelling out the full object every time.
        """
        if not isinstance(value, dict):
            return value
        coerced: dict[str, object] = {}
        for rule_id, spec in value.items():
            if isinstance(spec, bool):
                coerced[rule_id] = {"enabled": spec}
            elif isinstance(spec, str):
                text = spec.strip().lower()
                if text in {"off", "false", "no", "disabled"}:
                    coerced[rule_id] = {"enabled": False}
                elif text in {"on", "true", "yes", "enabled"}:
                    coerced[rule_id] = {"enabled": True}
                else:
                    coerced[rule_id] = {"severity": text}
            else:
                coerced[rule_id] = spec
        return coerced

    # -- application ------------------------------------------------------------
    def is_ignored(self, rel_path: str) -> bool:
        """Does any ignore pattern cover this repo-relative path?

        ``fnmatch`` alone treats ``*`` as matching separators, so ``vendor/*``
        would match nested files while ``build`` would not match ``build/x.py``.
        Both forms are what people mean, so a bare directory name and a prefix
        match are both honoured.
        """
        path = rel_path.replace("\\", "/")
        # Argus never reviews its own configuration. YAML is a reviewable
        # language, so without this the policy file shows up as a finding target
        # in every run of every repository that has one.
        if path in POLICY_FILENAMES:
            return True
        parts = path.split("/")
        for pattern in self.ignore:
            pat = pattern.replace("\\", "/").rstrip("/")
            if fnmatch.fnmatch(path, pat):
                return True
            if fnmatch.fnmatch(path, f"{pat}/*") or path.startswith(f"{pat}/"):
                return True
            # A bare name matches that directory at any depth (like .gitignore).
            if "/" not in pat and any(fnmatch.fnmatch(part, pat) for part in parts[:-1]):
                return True
        return False

    def rule_enabled(self, rule_id: str | None) -> bool:
        if rule_id is None:
            return True
        override = self.rules.get(rule_id)
        return True if override is None else override.enabled

    def severity_for(self, rule_id: str | None, default: Severity) -> Severity:
        if rule_id is None:
            return default
        override = self.rules.get(rule_id)
        if override is None or override.severity is None:
            return default
        return override.severity

    def resolved_languages(self, fallback: tuple[Language, ...]) -> tuple[Language, ...]:
        return resolve_languages(self.languages) if self.languages else fallback

    def resolved_agents(self, fallback: list[str]) -> list[str]:
        return list(self.agents) if self.agents else fallback


EMPTY_POLICY = RepoPolicy()


def policy_path(repo_path: Path | str) -> Path | None:
    root = Path(repo_path)
    for name in POLICY_FILENAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def load_policy(repo_path: Path | str) -> RepoPolicy:
    """Load ``.argus.yaml`` from a repository, or an empty policy if absent."""
    path = policy_path(repo_path)
    if path is None:
        return EMPTY_POLICY
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PolicyError(f"{path}: {exc}") from exc
    if raw is None:
        return EMPTY_POLICY
    if not isinstance(raw, dict):
        raise PolicyError(f"{path}: expected a mapping at the top level, got {type(raw).__name__}")
    try:
        policy = RepoPolicy.model_validate(raw)
    except Exception as exc:
        raise PolicyError(f"{path}: {exc}") from exc
    log.info("Loaded review policy from %s", path)
    return policy
