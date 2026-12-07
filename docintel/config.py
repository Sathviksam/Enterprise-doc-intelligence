"""Central settings. Change values here or in the .env file."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _optional_float(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    # Where documents live and where the search index is saved.
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "index"
    collection: str = "documents"

    # Chunking. 800 characters is roughly 200 tokens, which fits the default
    # embedding model (it reads at most about 256 tokens).
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Hugging Face models. Both run on your own machine, so they cost nothing.
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # Gemini (free tier). Model names change often: run `python cli.py models`
    # to list the names your key can use, then set GEMINI_MODEL in .env.
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    # Leave empty to use the model's default. Newer Gemini models work best at
    # their default temperature.
    gemini_temperature: float | None = _optional_float("GEMINI_TEMPERATURE")

    # Retrieval sizes.
    candidates: int = 20   # chunks each retriever contributes before reranking
    top_k: int = 5         # chunks finally sent to the model

    # If a reranked chunk scores below this, it is not sent to the model; if none
    # pass, the answer is "not found". A starting guess: tune it with `ask --show-scores`.
    min_rerank_score: float = float(os.getenv("MIN_RERANK_SCORE", "-3.0"))

    # ---- Web app ----
    workspaces_dir: Path = ROOT / "workspaces"
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "15"))
    max_files: int = int(os.getenv("MAX_FILES", "20"))
    questions_per_minute: int = int(os.getenv("QUESTIONS_PER_MINUTE", "8"))
    workspace_ttl_days: int = int(os.getenv("WORKSPACE_TTL_DAYS", "7"))   # 0 = never delete
    # Optional shared access code. Empty = no login screen.
    access_code: str = os.getenv("ACCESS_CODE", "")
    # Signs the login cookie. Set SECRET_KEY in .env so logins survive a restart.
    secret_key: str = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    # Set COOKIE_SECURE=1 when the site is served over HTTPS.
    cookie_secure: bool = os.getenv("COOKIE_SECURE", "") == "1"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma"

    @property
    def chunks_file(self) -> Path:
        return self.index_dir / "chunks.json"
