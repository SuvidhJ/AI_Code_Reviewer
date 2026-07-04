"""Vector store behind a protocol (ADR-0003).

Default: ChromaDB (embedded ``PersistentClient``, or a server via ``chroma_url``).
Fallback: a pure-Python in-memory cosine store, so the whole pipeline runs even
where chromadb is not installed (keeps tests and the demo dependency-light).
Argus computes embeddings itself and passes vectors in, so the store never needs
its own embedding function.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)


class VectorStore(Protocol):
    def upsert(
        self, collection: str, ids: list[str], embeddings: list[list[float]],
        documents: list[str], metadatas: list[dict],
    ) -> None: ...

    def query(
        self, collection: str, embedding: list[float], top_k: int,
    ) -> list[tuple[str, str, dict, float]]:
        """Return (id, document, metadata, similarity) tuples, best first."""

    def count(self, collection: str) -> int: ...

    def reset(self, collection: str) -> None: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryVectorStore:
    """Deterministic fallback store; also handy for unit tests."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, tuple[list[float], str, dict]]] = {}

    def upsert(self, collection, ids, embeddings, documents, metadatas):
        col = self._data.setdefault(collection, {})
        for i, emb, doc, meta in zip(ids, embeddings, documents, metadatas, strict=True):
            col[i] = (emb, doc, meta)

    def query(self, collection, embedding, top_k):
        col = self._data.get(collection, {})
        scored = [
            (i, doc, meta, _cosine(embedding, emb)) for i, (emb, doc, meta) in col.items()
        ]
        scored.sort(key=lambda t: t[3], reverse=True)
        return scored[:top_k]

    def count(self, collection):
        return len(self._data.get(collection, {}))

    def reset(self, collection):
        self._data.pop(collection, None)


class ChromaVectorStore:
    """ChromaDB-backed store (embedded or server)."""

    def __init__(self, persist_dir: Path | None = None, url: str = "") -> None:
        import chromadb

        if url:
            host, _, port = url.replace("http://", "").replace("https://", "").partition(":")
            self._client = chromadb.HttpClient(host=host or "localhost", port=int(port or 8000))
        else:
            persist_dir = persist_dir or Path("data/chroma")
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._cols: dict = {}

    def _col(self, name: str):
        if name not in self._cols:
            self._cols[name] = self._client.get_or_create_collection(
                name=name, metadata={"hnsw:space": "cosine"}
            )
        return self._cols[name]

    def upsert(self, collection, ids, embeddings, documents, metadatas):
        # Chroma rejects empty-dict metadata; ensure a stable placeholder.
        metas = [m or {"_": ""} for m in metadatas]
        self._col(collection).upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metas)

    def query(self, collection, embedding, top_k):
        col = self._col(collection)
        if col.count() == 0:
            return []
        res = col.query(
            query_embeddings=[embedding],
            n_results=min(top_k, col.count()),
            include=["documents", "metadatas", "distances"],
        )
        out = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for i, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
            out.append((i, doc, meta, 1.0 - float(dist)))  # cosine distance → similarity
        return out

    def count(self, collection):
        return self._col(collection).count()

    def reset(self, collection):
        with contextlib.suppress(Exception):  # collection may not exist yet
            self._client.delete_collection(collection)
        self._cols.pop(collection, None)


def build_vector_store(persist_dir: Path | None = None, url: str = "") -> VectorStore:
    try:
        return ChromaVectorStore(persist_dir=persist_dir, url=url)
    except Exception as exc:
        log.info("ChromaDB unavailable (%s); using in-memory vector store", exc)
        return InMemoryVectorStore()


def dump_meta(meta: dict) -> dict:
    """Chroma metadata values must be scalars; JSON-encode nested pieces."""
    out = {}
    for k, v in meta.items():
        out[k] = v if isinstance(v, (str, int, float, bool)) else json.dumps(v)
    return out
