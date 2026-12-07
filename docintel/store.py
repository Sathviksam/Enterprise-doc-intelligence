"""Step 4: save chunks in ChromaDB (meaning search) and a JSON file (keyword search)."""
from __future__ import annotations

import json
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document


class IndexNotFoundError(RuntimeError):
    """Raised when you ask a question before running `ingest`."""


def _open(embeddings, chroma_dir: Path, collection: str) -> Chroma:
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(chroma_dir),
        # cosine distance fits normalised sentence embeddings
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=ChromaSettings(anonymized_telemetry=False),
    )


def open_vector_store(embeddings, chroma_dir: Path, collection: str, reset: bool = False) -> Chroma:
    store = _open(embeddings, chroma_dir, collection)
    if reset:
        store.delete_collection()
        store = _open(embeddings, chroma_dir, collection)
    return store


def add_chunks(store: Chroma, chunks: list[Document], batch_size: int = 128) -> None:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])


def save_chunks(chunks: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"text": c.page_content, "metadata": c.metadata} for c in chunks]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def load_chunks(path: Path) -> list[Document]:
    if not path.exists():
        raise IndexNotFoundError("No index found. Run: python cli.py ingest")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [Document(page_content=r["text"], metadata=r["metadata"]) for r in rows]
