"""Embedders, BM25, and hybrid retrieval."""

from argus.rag.embeddings import HashingEmbedder
from argus.rag.retriever import BM25Index, HybridRetriever
from argus.rag.store import InMemoryVectorStore


def test_hash_embedder_is_deterministic_and_normalized():
    emb = HashingEmbedder()
    v1 = emb.embed(["def authenticate(user): ..."])[0]
    v2 = emb.embed(["def authenticate(user): ..."])[0]
    assert v1 == v2
    assert len(v1) == 384
    assert abs(sum(x * x for x in v1) - 1.0) < 1e-9
    assert emb.embed(["something else entirely"])[0] != v1


def _build_retriever(docs: dict[str, tuple[str, dict]]) -> HybridRetriever:
    emb = HashingEmbedder()
    store = InMemoryVectorStore()
    bm25 = BM25Index()
    ids = list(docs)
    texts = [docs[i][0] for i in ids]
    metas = [docs[i][1] for i in ids]
    store.upsert("code", ids, emb.embed(texts), texts, metas)
    for i in ids:
        bm25.add(i, docs[i][0], docs[i][1])
    bm25.finalize()
    return HybridRetriever(store, emb, "code", bm25)


DOCS = {
    "c1": ("def authenticate_user(username, password):\n    check_password(password)", {"file": "auth.py", "symbol": "authenticate_user"}),
    "c2": ("def render_template(name):\n    return env.get(name)", {"file": "views.py", "symbol": "render_template"}),
    "c3": ("def charge_payment(amount, card):\n    gateway.charge(card, amount)", {"file": "pay.py", "symbol": "charge_payment"}),
}


def test_bm25_ranks_exact_identifier_matches_first():
    bm25 = BM25Index()
    for cid, (text, meta) in DOCS.items():
        bm25.add(cid, text, meta)
    bm25.finalize()
    hits = bm25.search("authenticate_user password check", top_k=3)
    assert hits[0][0] == "c1"


def test_hybrid_retrieval_relevance_and_determinism():
    retriever = _build_retriever(DOCS)
    hits1 = retriever.retrieve("password authentication logic", top_k=2)
    hits2 = retriever.retrieve("password authentication logic", top_k=2)
    assert [h.chunk_id for h in hits1] == [h.chunk_id for h in hits2]
    assert hits1[0].chunk_id == "c1"


def test_exclude_files_filters_reviewed_code():
    retriever = _build_retriever(DOCS)
    hits = retriever.retrieve("password authentication", top_k=3, exclude_files={"auth.py"})
    assert all(h.file != "auth.py" for h in hits)


def test_empty_corpus_returns_nothing():
    retriever = _build_retriever({})
    assert retriever.retrieve("anything", top_k=5) == []
