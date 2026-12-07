"""Step 6: rerank with a cross-encoder (Hugging Face, runs locally)."""
from __future__ import annotations

from langchain_core.documents import Document


class CrossEncoderReranker:
    """Reads the question and a chunk together and gives one relevance score.

    Search (steps 4 and 5) is fast but rough: it compares pre-computed vectors.
    A cross-encoder is slower but much more accurate, so we only run it on the
    ~20 candidates that search already found.
    Higher score = more relevant. Scores are not limited to 0..1.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[tuple[Document, float]]:
        if not docs:
            return []
        scores = self._load().predict([(query, d.page_content) for d in docs])
        ranked = sorted(zip(docs, (float(s) for s in scores)), key=lambda p: p[1], reverse=True)
        return ranked[:top_k]
