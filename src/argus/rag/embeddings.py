"""Embedding providers behind a common protocol (ADR-0003).

* ``HashingEmbedder`` — deterministic, zero-dependency, always available. Used
  for CI/offline/demo where reproducibility matters more than semantic quality.
* ``FastEmbedEmbedder`` — local ONNX model (bge-small), good quality, no torch.
  Optional extra; loaded only when selected and installed.

``build_embedder`` picks based on settings, with ``auto`` preferring fastembed
when importable and falling back to hashing.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol, runtime_checkable

log = logging.getLogger(__name__)

EMBED_DIM = 384
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[^\sA-Za-z0-9]")


@runtime_checkable
class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbedder:
    """Feature-hashed token + char-trigram embedding, L2-normalized.

    Deterministic across processes and machines (stdlib sha256 hashing, no PRNG
    seed dependence), so retrieval order is stable in tests.
    """

    name = "hash"
    dim = EMBED_DIM

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _tokenize(text)
        for tok in tokens:
            self._add(vec, f"tok:{tok}", 1.0)
            for i in range(len(tok) - 2):  # char trigrams for sub-token signal
                self._add(vec, f"tri:{tok[i:i+3]}", 0.5)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _add(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode()).digest()
        idx = int.from_bytes(digest[:4], "big") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[idx] += sign * weight

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed (bge-small-en-v1.5)."""

    name = "fastembed"
    dim = EMBED_DIM

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("fastembed not installed. Run: pip install 'argus-review[embeddings]'") from exc
        self._model = TextEmbedding(model_name=model_name)
        self.model_name = model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]


def build_embedder(kind: str = "auto") -> Embedder:
    kind = kind.lower()
    if kind == "hash":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder()
    # auto
    try:
        return FastEmbedEmbedder()
    except Exception as exc:
        log.info("fastembed unavailable (%s); using deterministic hash embedder", exc)
        return HashingEmbedder()
