"""Hybrid retrieval: vector search plus BM25 keyword search, fused by rank."""

from manual_assistant.keyword import BM25Index
from manual_assistant.models import RetrievedChunk
from manual_assistant.store import VectorStore, embedding_text

RRF_K = 60  # the usual constant (Cormack et al., 2009); larger flattens the rank differences
CANDIDATES = 20  # results taken from each search before fusing; should be >= top_k


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: an id scores sum(1 / (k + rank)) over the lists it appears in.

    Only ranks are used, so BM25 and cosine scores never need a common scale. Ties keep
    the order of first appearance, so the first ranking (vector) breaks them.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    """Runs both searches and fuses them; every hit keeps its cosine score for Gate 1."""

    def __init__(self, store: VectorStore, candidates: int = CANDIDATES) -> None:
        self._store = store
        self._candidates = candidates
        # The keyword index is built in memory from the chunks already in Chroma.
        chunks = store.chunks()
        self._chunks = {c.id: c for c in chunks}
        self._index = BM25Index([c.id for c in chunks], [embedding_text(c) for c in chunks])

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        vector_hits = self._store.search(query, self._candidates)
        keyword_hits = self._index.search(query, self._candidates)
        fused = rrf_fuse([[h.id for h in vector_hits], [i for i, _ in keyword_hits]])[:top_k]

        # Chunks found by keyword search only have no cosine yet: compute it.
        cosines = {h.id: h.score for h in vector_hits}
        cosines.update(self._store.cosine_scores(query, [i for i, _ in fused if i not in cosines]))
        bm25 = dict(keyword_hits)
        hits = []
        for rank, (chunk_id, _) in enumerate(fused, start=1):
            chunk = self._chunks[chunk_id]
            hits.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=chunk.text,
                    score=cosines[chunk_id],
                    title=chunk.title,
                    section=chunk.section,
                    url=chunk.url,
                    bm25_score=bm25.get(chunk_id),
                    fused_rank=rank,
                )
            )
        return hits


def build_retriever(store: VectorStore, mode: str) -> VectorStore | HybridRetriever:
    """The retriever for MA_RETRIEVAL_MODE: the vector store itself, or hybrid on top of it."""
    if mode == "hybrid":
        return HybridRetriever(store)
    if mode == "vector":
        return store
    raise ValueError(f"unknown retrieval mode {mode!r} (expected 'vector' or 'hybrid')")
