"""Hybrid retrieval: dense vectors + BM25, fused with reciprocal rank fusion.

Dense retrieval catches semantic similarity; BM25 catches exact identifier
overlap (which matters a lot for code). RRF combines their rankings without
tuning a score-scale mixing weight. Small boosts reward same-file and
symbol-name matches.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from ..schemas.review import ContextChunk
from .embeddings import Embedder
from .store import VectorStore

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _terms(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


@dataclass
class _Doc:
    chunk_id: str
    text: str
    meta: dict
    terms: list[str]


class BM25Index:
    """Minimal in-memory BM25 over the indexed chunk corpus."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs: list[_Doc] = []
        self.df: dict[str, int] = defaultdict(int)
        self.avgdl = 0.0

    def add(self, chunk_id: str, text: str, meta: dict) -> None:
        terms = _terms(text)
        self.docs.append(_Doc(chunk_id, text, meta, terms))
        for term in set(terms):
            self.df[term] += 1

    def finalize(self) -> None:
        if self.docs:
            self.avgdl = sum(len(d.terms) for d in self.docs) / len(self.docs)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if not self.docs:
            return []
        n = len(self.docs)
        q_terms = _terms(query)
        scores: list[tuple[str, float]] = []
        for doc in self.docs:
            if not doc.terms:
                continue
            tf = defaultdict(int)
            for t in doc.terms:
                tf[t] += 1
            dl = len(doc.terms)
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                score += idf * (freq * (self.k1 + 1)) / (denom or 1.0)
            if score > 0:
                scores.append((doc.chunk_id, score))
        scores.sort(key=lambda t: t[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        collection: str,
        bm25: BM25Index,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.collection = collection
        self.bm25 = bm25
        self.rrf_k = rrf_k
        self._docs: dict[str, tuple[str, dict]] = {d.chunk_id: (d.text, d.meta) for d in bm25.docs}

    def retrieve(
        self, query: str, top_k: int = 8, exclude_files: set[str] | None = None
    ) -> list[ContextChunk]:
        exclude_files = exclude_files or set()
        pool = max(top_k * 3, 15)

        q_emb = self.embedder.embed([query])[0]
        dense = self.store.query(self.collection, q_emb, pool)
        dense_rank = {cid: i for i, (cid, *_rest) in enumerate(dense)}
        for cid, doc, meta, _sim in dense:
            self._docs.setdefault(cid, (doc, meta))

        sparse = self.bm25.search(query, pool)
        sparse_rank = {cid: i for i, (cid, _s) in enumerate(sparse)}

        # Reciprocal rank fusion.
        fused: dict[str, float] = defaultdict(float)
        for cid, rank in dense_rank.items():
            fused[cid] += 1.0 / (self.rrf_k + rank + 1)
        for cid, rank in sparse_rank.items():
            fused[cid] += 1.0 / (self.rrf_k + rank + 1)

        q_terms = set(_terms(query))
        results: list[ContextChunk] = []
        for cid, score in fused.items():
            doc, meta = self._docs.get(cid, ("", {}))
            file = meta.get("file", "")
            if file in exclude_files:
                continue
            symbol = meta.get("symbol") or None
            boost = 0.0
            if symbol and symbol.lower() in q_terms:
                boost += 0.05
            results.append(
                ContextChunk(chunk_id=cid, file=file, symbol=symbol, text=doc, score=score + boost)
            )
        results.sort(key=lambda c: c.score, reverse=True)
        return results[:top_k]
