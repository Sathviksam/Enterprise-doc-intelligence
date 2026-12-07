"""Step 5: hybrid search = meaning search (Chroma) + keyword search (BM25), fused with RRF."""
from __future__ import annotations

import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "the", "to", "what",
    "when", "which", "who", "with",
}
MODES = ("vector", "keyword", "hybrid")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. 'ERR-4021' becomes ['err', '4021']."""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class KeywordIndex:
    """BM25: scores chunks by how many query words they contain, rare words count more."""

    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[Document]:
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [self.chunks[i] for i in order if scores[i] > 0]


def reciprocal_rank_fusion(
    rankings: list[list[Document]], k: int = 60
) -> list[tuple[Document, float]]:
    """Merge several ranked lists into one.

    A chunk at rank r in a list earns 1 / (k + r). Scores add up across lists, so
    a chunk that both searches like comes out on top. Only ranks are used, so the
    different score scales of Chroma and BM25 do not matter.
    """
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            chunk_id = doc.metadata["chunk_id"]
            documents[chunk_id] = doc
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    fused = [(documents[cid], score) for cid, score in scores.items()]
    return sorted(fused, key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    def __init__(self, vector_store, keyword_index: KeywordIndex):
        self.vector_store = vector_store
        self.keyword_index = keyword_index

    def search(self, query: str, mode: str, k: int, per_retriever: int | None = None) -> list[Document]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        n = per_retriever or k
        if mode == "vector":
            return self.vector_store.similarity_search(query, k=k)
        if mode == "keyword":
            return self.keyword_index.search(query, k)
        vector_hits = self.vector_store.similarity_search(query, k=n)
        keyword_hits = self.keyword_index.search(query, n)
        fused = reciprocal_rank_fusion([vector_hits, keyword_hits])
        return [doc for doc, _ in fused[:k]]
