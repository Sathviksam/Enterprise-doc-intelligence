"""Ties the steps together: ingest() builds the index, ask() answers a question."""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator

from langchain_core.documents import Document

from .chunking import split_documents
from .config import Settings
from .embeddings import get_embeddings
from .generation import (NOT_FOUND, Answer, condense_question, generate_answer, get_llm,
                         make_sources, stream_answer)
from .loaders import load_documents, load_file, ocr_available
from .rerank import CrossEncoderReranker
from .retrieval import MODES, HybridRetriever, KeywordIndex
from .store import (IndexNotFoundError, add_chunks, load_chunks, open_vector_store,
                    save_chunks)

log = logging.getLogger(__name__)

# "vector", "keyword" and "hybrid" skip reranking. They exist so `evaluate`
# can show what each step adds.
ALL_MODES = MODES + ("hybrid_rerank",)

# "What is this PDF about?", "Summarize the document", "What topics are covered?".
# These name no specific fact, so search cannot match them. We use the opening passages instead.
_DOC = r"(pdf|pdfs|document|documents|doc|docs|file|files|slides?|deck|presentation|spreadsheet|sheet|notes)"
_ASK = r"(about|summar\w*|overview|topics?|cover\w*|contain\w*|explain\w*|discuss\w*|include\w*)"
_OVERVIEW = re.compile(
    rf"\b(this|these|the|my|uploaded|attached)\s+{_DOC}\b.*\b{_ASK}\b"       # "the pdf explains about what"
    rf"|\b{_ASK}\b.*\b(this|these|the|my|uploaded|attached)\s+{_DOC}\b"      # "summarize the document"
    r"|\bwhat topics\b|\btopics (are )?(covered|discussed)\b",
    re.IGNORECASE,
)
OVERVIEW_CHUNKS_PER_FILE = 3
OVERVIEW_MAX_CHUNKS = 8


def is_overview_question(question: str) -> bool:
    return len(question) <= 200 and bool(_OVERVIEW.search(question))


class DocIntel:
    """Pass your own embeddings, reranker or llm to swap models (the tests do this)."""

    def __init__(self, settings: Settings | None = None, embeddings=None, reranker=None, llm=None):
        self.settings = settings or Settings()
        self._embeddings = embeddings
        self._reranker = reranker
        self._llm = llm
        self._retriever: HybridRetriever | None = None

    # ---- lazy parts: heavy models load only when first needed -------------
    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embeddings(self.settings.embedding_model)
        return self._embeddings

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.settings.reranker_model)
        return self._reranker

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm(self.settings.gemini_model, self.settings.gemini_temperature)
        return self._llm

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            s = self.settings
            if not s.chunks_file.exists():
                raise IndexNotFoundError("No index found. Run: python cli.py ingest")
            chunks = load_chunks(s.chunks_file)
            store = open_vector_store(self.embeddings, s.chroma_dir, s.collection)
            self._retriever = HybridRetriever(store, KeywordIndex(chunks))
        return self._retriever

    # ---- ingestion --------------------------------------------------------
    def ingest(self) -> dict:
        """Rebuild the whole index from the data folder."""
        s = self.settings
        documents = load_documents(s.data_dir)
        if not documents:
            raise FileNotFoundError(f"No supported files found in {s.data_dir}")
        chunks = split_documents(documents, s.chunk_size, s.chunk_overlap)

        store = open_vector_store(self.embeddings, s.chroma_dir, s.collection, reset=True)
        add_chunks(store, chunks)
        save_chunks(chunks, s.chunks_file)
        self._retriever = None  # reload on next question

        return {
            "files": len({d.metadata["source"] for d in documents}),
            "pages_or_documents": len(documents),
            "chunks": len(chunks),
        }

    # ---- incremental changes (used by the web app) -------------------------
    def _read_chunks(self) -> list[Document]:
        try:
            return load_chunks(self.settings.chunks_file)
        except IndexNotFoundError:
            return []

    def list_files(self) -> list[dict]:
        """Files in this index with their chunk counts."""
        counts: dict[str, int] = {}
        for chunk in self._read_chunks():
            counts[chunk.metadata["source"]] = counts.get(chunk.metadata["source"], 0) + 1
        files = []
        for name, n in sorted(counts.items()):
            path = self.settings.data_dir / name
            files.append({"name": name, "chunks": n, "size": path.stat().st_size if path.exists() else 0})
        return files

    def chunks_by_id(self, chunk_ids: list[str]) -> list[Document]:
        wanted = set(chunk_ids)
        return [c for c in self._read_chunks() if c.metadata["chunk_id"] in wanted]

    def add_file(self, path) -> dict:
        """Index one file. A file with the same name is replaced."""
        s = self.settings
        source = path.name
        documents = load_file(path, source)
        if not documents:
            hint = ""
            if path.suffix.lower() == ".pdf" and not ocr_available():
                hint = " This looks like a scanned PDF. For OCR run: pip install -r requirements-ocr.txt"
            raise ValueError("No readable text found." + hint)
        new_chunks = split_documents(documents, s.chunk_size, s.chunk_overlap)

        existing = self._read_chunks()
        old_ids = [c.metadata["chunk_id"] for c in existing if c.metadata["source"] == source]
        kept = [c for c in existing if c.metadata["source"] != source]

        store = open_vector_store(self.embeddings, s.chroma_dir, s.collection)
        if old_ids:
            store.delete(ids=old_ids)
        add_chunks(store, new_chunks)
        save_chunks(kept + new_chunks, s.chunks_file)
        self._retriever = None
        return {"name": source, "chunks": len(new_chunks)}

    def remove_file(self, source: str) -> bool:
        """Remove a file from the index and from disk. Returns False if it was not indexed."""
        s = self.settings
        existing = self._read_chunks()
        old_ids = [c.metadata["chunk_id"] for c in existing if c.metadata["source"] == source]
        if not old_ids:
            return False
        store = open_vector_store(self.embeddings, s.chroma_dir, s.collection)
        store.delete(ids=old_ids)
        save_chunks([c for c in existing if c.metadata["source"] != source], s.chunks_file)
        (s.data_dir / source).unlink(missing_ok=True)
        self._retriever = None
        return True

    # ---- retrieval --------------------------------------------------------
    def retrieve(self, question: str, mode: str = "hybrid_rerank",
                 k: int | None = None) -> list[tuple[Document, float | None]]:
        """Return (chunk, score) pairs. The score is None unless the reranker ran."""
        if mode not in ALL_MODES:
            raise ValueError(f"mode must be one of {ALL_MODES}, not {mode!r}")
        s = self.settings
        k = k or s.top_k
        if mode in MODES:
            return [(d, None) for d in self.retriever.search(question, mode, k, per_retriever=s.candidates)]
        candidates = self.retriever.search(question, "hybrid", s.candidates, per_retriever=s.candidates)
        return self.reranker.rerank(question, candidates, k)

    # ---- question answering ----------------------------------------------
    def _prepare(self, question: str, history: list[dict] | None):
        """Make the question standalone, search, and keep only relevant chunks."""
        # `self.llm` is only touched when there is a history, so a first question needs
        # no model call before retrieval.
        standalone = condense_question(self.llm, question, history) if history else question
        if is_overview_question(standalone):
            overview = self._overview_chunks()
            if overview:
                return standalone, make_sources(overview), overview
        ranked = self.retrieve(standalone, "hybrid_rerank")
        sources = make_sources(ranked)
        # Sending weak chunks to the model adds noise and costs tokens. If nothing is
        # left, we do not spend a model call.
        relevant = [(d, sc) for d, sc in ranked if sc >= self.settings.min_rerank_score]
        return standalone, sources, relevant

    def _overview_chunks(self) -> list[tuple[Document, float | None]]:
        """The first few passages of every file, in order. Score is None (nothing was ranked)."""
        per_file: dict[str, list[Document]] = {}
        for chunk in self._read_chunks():
            group = per_file.setdefault(chunk.metadata["source"], [])
            if len(group) < OVERVIEW_CHUNKS_PER_FILE:
                group.append(chunk)
        picked = [c for group in per_file.values() for c in group][:OVERVIEW_MAX_CHUNKS]
        return [(c, None) for c in picked]

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        """Answer a question. `history` is a list of {"role": "user"|"assistant", "content": str}."""
        standalone, sources, relevant = self._prepare(question, history)
        if relevant:
            answer = generate_answer(self.llm, standalone, relevant)
            answer.question = question
        else:
            answer = Answer(question=question, text=NOT_FOUND, sources=sources, answered=False)
        answer.standalone_question = standalone
        return answer

    def ask_stream(self, question: str, history: list[dict] | None = None) -> Iterator[dict]:
        """Like ask(), but yields events: rewrite, token (many), then done."""
        standalone, sources, relevant = self._prepare(question, history)
        if standalone != question:
            yield {"type": "rewrite", "text": standalone}
        if not relevant:
            answer = Answer(question=question, text=NOT_FOUND, sources=sources, answered=False,
                            standalone_question=standalone)
            yield {"type": "done", "answer": answer}
            return
        for kind, payload in stream_answer(self.llm, standalone, relevant):
            if kind == "token":
                yield {"type": "token", "text": payload}
            else:
                payload.question = question
                payload.standalone_question = standalone
                yield {"type": "done", "answer": payload}