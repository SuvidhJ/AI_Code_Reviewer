"""Repository identity normalization.

A ``repo_id`` is used verbatim as a database key and inside vector-store
collection names, which have strict character rules (Chroma: alphanumeric
start/end, ``[a-zA-Z0-9._-]`` body, length limits). User-supplied ids and
directory names ("My Project", "AI CODE REVIEWER") must therefore be
normalized once, at the service boundary, so every subsystem sees the same
canonical id.
"""

from __future__ import annotations

import hashlib
import re

_INVALID = re.compile(r"[^a-z0-9._-]+")
_EDGE = re.compile(r"^[._-]+|[._-]+$")
_MAX_LEN = 64


def normalize_repo_id(raw: str) -> str:
    """Deterministic slug safe for DB keys and vector-store collection names."""
    slug = _INVALID.sub("-", raw.strip().lower())
    slug = re.sub(r"-{2,}", "-", slug)
    slug = _EDGE.sub("", slug)
    if len(slug) > _MAX_LEN:
        slug = slug[:_MAX_LEN].rstrip("._-")
    if len(slug) < 3:
        # Too little survived (e.g. all-symbol names): make it valid but stable.
        slug = f"repo-{hashlib.sha256(raw.encode()).hexdigest()[:8]}"
    return slug
