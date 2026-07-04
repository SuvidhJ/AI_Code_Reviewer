"""Exemplar store: embed feedback decisions and retrieve similar ones.

At review time the most similar past decisions are injected into an agent's
prompt as "prior team decisions", steering the LLM on novel findings that
calibration keys cannot reach (ADR-0004, mechanism 2).
"""

from __future__ import annotations

from ..rag.embeddings import Embedder
from ..rag.store import VectorStore, dump_meta
from ..schemas.common import Category, Verdict
from ..schemas.feedback import Exemplar, FeedbackEvent
from ..schemas.findings import Finding


def feedback_collection(repo_id: str) -> str:
    return f"feedback_{repo_id}"


def _exemplar_text(title: str, message: str, snippet: str | None) -> str:
    parts = [title, message]
    if snippet:
        parts.append(snippet)
    return "\n".join(parts)


class ExemplarStore:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def add(self, repo_id: str, event: FeedbackEvent, finding: Finding) -> None:
        text = _exemplar_text(finding.title, finding.message, finding.snippet)
        emb = self.embedder.embed([text])[0]
        meta = {
            "verdict": event.verdict.value,
            "category": finding.category.value,
            "title": finding.title,
            "message": finding.message,
            "file": finding.file,
            "snippet": finding.snippet or "",
            "edit_text": event.edit_text or "",
            "note": event.note or "",
        }
        self.store.upsert(
            feedback_collection(repo_id),
            ids=[event.id],
            embeddings=[emb],
            documents=[text],
            metadatas=[dump_meta(meta)],
        )

    def similar(self, repo_id: str, query_text: str, top_k: int = 3) -> list[Exemplar]:
        collection = feedback_collection(repo_id)
        if self.store.count(collection) == 0:
            return []
        emb = self.embedder.embed([query_text])[0]
        hits = self.store.query(collection, emb, top_k)
        exemplars: list[Exemplar] = []
        for _id, _doc, meta, sim in hits:
            try:
                exemplars.append(
                    Exemplar(
                        verdict=Verdict(meta.get("verdict", "reject")),
                        category=Category(meta.get("category", "maintainability")),
                        title=meta.get("title", ""),
                        message=meta.get("message", ""),
                        file=meta.get("file", ""),
                        snippet=meta.get("snippet") or None,
                        edit_text=meta.get("edit_text") or None,
                        note=meta.get("note") or None,
                        similarity=sim,
                    )
                )
            except ValueError:
                continue
        return exemplars

    def reset(self, repo_id: str) -> None:
        self.store.reset(feedback_collection(repo_id))
