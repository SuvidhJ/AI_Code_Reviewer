"""Persistent response cache for LLM calls.

Every finding Argus produces costs a model call, and free tiers are budgeted in
*requests*, not tokens. Re-reviewing a branch after changing one file, re-running
a failed CI job, or iterating on a prompt for a different agent would otherwise
re-ask questions already answered — the same file, the same system prompt, the
same schema, a different day.

The key is the whole request (provider, model, system, user, schema, token
budget), so a cache hit is only ever returned for a byte-identical question.
Anything that would change the answer changes the key: edit a line of code,
bump a prompt version, switch models, and the entry is simply never consulted
again.

Storage is one SQLite file with a connection per operation — the verifier and
reviewers call concurrently from a thread pool, and a short-lived connection is
both simpler and safer than sharing one. A cache failure is never fatal: it
degrades to a normal API call.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from ..schemas.llm import LLMRequest

log = logging.getLogger(__name__)


def cache_key(provider: str, model: str, request: LLMRequest) -> str:
    """Stable digest of everything that could change the response."""
    schema = json.dumps(request.response_model.model_json_schema(), sort_keys=True)
    digest = hashlib.sha256()
    for part in (
        provider,
        model,
        request.system,
        request.user,
        request.response_model.__name__,
        schema,
        str(request.max_output_tokens),
    ):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")  # unambiguous field separator
    return digest.hexdigest()


class ResponseCache(Protocol):
    def get(self, key: str) -> str | None: ...
    def put(self, key: str, text: str, provider: str, model: str) -> None: ...


class SqliteResponseCache:
    """SQLite-backed cache of raw completion text."""

    def __init__(self, path: Path | str, ttl_hours: int = 0) -> None:
        self.path = Path(path)
        self.ttl_hours = ttl_hours
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS responses (
                       key TEXT PRIMARY KEY,
                       text TEXT NOT NULL,
                       provider TEXT NOT NULL DEFAULT '',
                       model TEXT NOT NULL DEFAULT '',
                       created_at TEXT NOT NULL
                   )"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        # WAL lets the reviewer threads read while one of them writes.
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def get(self, key: str) -> str | None:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT text, created_at FROM responses WHERE key = ?", (key,)
                ).fetchone()
        except sqlite3.Error as exc:
            log.debug("LLM cache read failed (%s); treating as a miss", exc)
            return None
        if row is None:
            return None
        if self._expired(row[1]):
            self.delete(key)
            return None
        return row[0]

    def put(self, key: str, text: str, provider: str = "", model: str = "") -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO responses (key, text, provider, model, created_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (key, text, provider, model, datetime.now(UTC).isoformat()),
                )
        except sqlite3.Error as exc:
            # Never fail a review because the cache could not be written.
            log.debug("LLM cache write failed (%s); continuing", exc)

    def delete(self, key: str) -> None:
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM responses WHERE key = ?", (key,))
        except sqlite3.Error:
            pass

    def clear(self) -> int:
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
            conn.execute("DELETE FROM responses")
        return int(n)

    def stats(self) -> dict:
        with self._connect() as conn:
            n, oldest, newest = conn.execute(
                "SELECT COUNT(*), MIN(created_at), MAX(created_at) FROM responses"
            ).fetchone()
        return {
            "entries": int(n),
            "oldest": oldest,
            "newest": newest,
            "path": str(self.path),
            "ttl_hours": self.ttl_hours,
        }

    def _expired(self, created_at: str) -> bool:
        if self.ttl_hours <= 0:
            return False
        try:
            age = datetime.now(UTC) - datetime.fromisoformat(created_at)
        except ValueError:
            return True  # unparseable timestamp: treat as stale
        return age.total_seconds() > self.ttl_hours * 3600
