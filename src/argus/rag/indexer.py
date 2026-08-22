"""Repository indexing and retriever construction.

Indexing chunks every Python file, embeds the chunks, and upserts them into the
vector store under a per-repo collection. A BM25 sidecar index is persisted
alongside as JSON so hybrid retrieval survives process restarts without a
second service.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from ..languages import LANGUAGES, Language, matches
from ..policy import load_policy
from .chunker import chunk_source
from .embeddings import Embedder, build_embedder
from .retriever import BM25Index, HybridRetriever
from .store import VectorStore, build_vector_store, dump_meta

log = logging.getLogger(__name__)

_SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache",
    ".ruff_cache", ".pytest_cache", ".tox", ".eggs", "build", "dist",
    "vendor", "target", ".next", ".terraform", ".gradle",
}
DEFAULT_MAX_FILE_KB = 400


def iter_source_files(
    root: Path,
    max_file_kb: int = DEFAULT_MAX_FILE_KB,
    languages: tuple[Language, ...] = LANGUAGES,
) -> list[Path]:
    """Every reviewable file under ``root``, sorted, size-capped.

    Walks with directory pruning rather than a recursive glob: on a polyglot
    repo the skipped trees (``node_modules``, ``target``, ``.git``) are the
    large ones, and descending into them just to discard the results dominates
    discovery time.
    """
    root = root.resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune in place so os.walk never descends. Compare against directory
        # names inside the repo only — the repo may itself legitimately live
        # under a directory named e.g. "build" or "dist".
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in filenames:
            path = Path(dirpath) / name
            if not matches(path, languages):
                continue
            try:
                if path.stat().st_size > max_file_kb * 1024:
                    log.warning("Skipping %s: larger than %d KB", path, max_file_kb)
                    continue
            except OSError:
                continue
            files.append(path)
    return sorted(files)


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

        # Honour the repository's own policy here too: a file excluded from
        # review must not come back as retrieved "related code" in a prompt.
        policy = load_policy(repo_path)
        languages = policy.resolved_languages(self.settings.review_languages())
        files = [
            f
            for f in iter_source_files(repo_path, self.settings.max_file_kb, languages)
            if not policy.is_ignored(str(f.relative_to(repo_path)))
        ]
        all_ids, all_emb, all_docs, all_meta = [], [], [], []
        bm25_records = []
        chunk_count = 0
        for file in files:
            rel = str(file.relative_to(repo_path))
            source = file.read_text(encoding="utf-8", errors="replace")
            for chunk in chunk_source(rel, source, self.settings.chunk_max_lines):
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

    def has_index(self, repo_id: str) -> bool:
        return self._bm25_path(repo_id).exists()

    def drop_index(self, repo_id: str) -> None:
        self.store.reset(code_collection(repo_id))
        self._bm25_path(repo_id).unlink(missing_ok=True)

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
