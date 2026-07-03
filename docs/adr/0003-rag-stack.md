# ADR-0003: RAG stack — symbol chunks, local embeddings, Chroma, hybrid retrieval

**Status:** Accepted · 2026-07-03

## Context
Agents need cross-file context. Constraints: no paid API dependency, lean Docker
images, deterministic CI.

## Decision
- **Chunking:** AST-symbol-aware — one chunk per function/class with a synthesized
  header (module path, parent class), line-window fallback for module-level code and
  non-Python files.
- **Embeddings:** `Embedder` protocol. Default `fastembed` (ONNX, `bge-small-en-v1.5`,
  384-dim, no torch) as an optional extra; deterministic `HashingEmbedder` (feature-
  hashed token n-grams, 384-dim) always available for CI/offline/demo.
- **Store:** ChromaDB embedded (`PersistentClient`); `ARGUS_CHROMA_URL` switches to a
  Chroma server for multi-process deployments. Behind a `VectorStore` protocol.
- **Retrieval:** hybrid — dense cosine + in-house BM25 fused with reciprocal rank
  fusion, small boosts for same-file and symbol-name matches.

## Consequences
- The no-API-key constraint is satisfied structurally (local embeddings), not just in
  test mode; images stay in the hundreds of MB, not GB.
- bge-small is weaker than API embeddings; BM25 fusion compensates for code retrieval
  and the protocol allows swapping providers later.
- Hash embeddings are semantically weak — used where determinism matters more than
  retrieval quality (CI, demo), which only assert pipeline mechanics.
