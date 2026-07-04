"""Repository indexing and retriever construction.

Indexing chunks every Python file, embeds the chunks, and upserts them into the
vector store under a per-repo collection. A BM25 sidecar index is persisted
alongside as JSON so hybrid retrieval survives process restarts without a
second service.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from .chunker import chunk_python
from .embeddings import Embedder, build_embedder
from .retriever import BM25Index, HybridRetriever
from .store import VectorStore, build_vector_store, dump_meta

log = logging.getLogger(__name__)

_SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache", ".ruff_cache", "data", ".pytest_cache"}


def iter_python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


def code_collection(repo_id: str) -> str:
    return f"code_{repo_id}"


@dataclass
class IndexResult:
    repo_id: str
    files: int
    chunks: int


class Indexer:
    def __init__(self, settings: Settings, store: VectorStore | None = None, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.embedder = embedder or build_embedder(settings.embedder)
        self.store = store or build_vector_store(
            persist_dir=settings.data_dir / "chroma", url=settings.chroma_url
        )

    def _bm25_path(self, repo_id: str) -> Path:
        d = self.settings.data_dir / "bm25"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{repo_id}.json"

    def index_repo(self, repo_path: Path, repo_id: str) -> IndexResult:
        collection = code_collection(repo_id)
        self.store.reset(collection)

        files = iter_python_files(repo_path)
        all_ids, all_emb, all_docs, all_meta = [], [], [], []
        bm25_records = []
        chunk_count = 0
        for file in files:
            rel = str(file.relative_to(repo_path))
            source = file.read_text(encoding="utf-8", errors="replace")
            for chunk in chunk_python(rel, source, self.settings.chunk_max_lines):
                meta = {"file": rel, "symbol": chunk.symbol or "", "start_line": chunk.start_line}
                all_ids.append(chunk.chunk_id)
                all_docs.append(chunk.embed_text())
                all_meta.append(dump_meta(meta))
                bm25_records.append({"id": chunk.chunk_id, "text": chunk.embed_text(), "meta": meta})
                chunk_count += 1

        if all_docs:
            embeddings = self.embedder.embed(all_docs)
            all_emb.extend(embeddings)
            # Upsert in batches to keep memory bounded on large repos.
            for start in range(0, len(all_ids), 256):
                sl = slice(start, start + 256)
                self.store.upsert(collection, all_ids[sl], all_emb[sl], all_docs[sl], all_meta[sl])

        self._bm25_path(repo_id).write_text(json.dumps(bm25_records))
        log.info("Indexed repo %s: %d files, %d chunks", repo_id, len(files), chunk_count)
        return IndexResult(repo_id=repo_id, files=len(files), chunks=chunk_count)

    def build_retriever(self, repo_id: str) -> HybridRetriever:
        bm25 = BM25Index()
        path = self._bm25_path(repo_id)
        if path.exists():
            for rec in json.loads(path.read_text()):
                bm25.add(rec["id"], rec["text"], rec["meta"])
        bm25.finalize()
        return HybridRetriever(
            store=self.store,
            embedder=self.embedder,
            collection=code_collection(repo_id),
            bm25=bm25,
            rrf_k=60,
        )
