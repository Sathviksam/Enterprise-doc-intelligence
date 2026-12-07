"""Test helpers: fake embeddings, reranker and model, so tests need no downloads or API key."""
import hashlib
import math
import re
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, AIMessageChunk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docintel.config import Settings  # noqa: E402
from docintel.pipeline import DocIntel  # noqa: E402


class FakeEmbeddings(Embeddings):
    """Hashes words into a 128-number vector. Similar words give similar vectors."""

    DIM = 128

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for token in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class OverlapReranker:
    """Scores a chunk by how many query words it contains."""

    def rerank(self, query, docs, top_k):
        words = set(re.findall(r"\w+", query.lower()))
        scored = [(d, float(len(words & set(re.findall(r"\w+", d.page_content.lower()))))) for d in docs]
        return sorted(scored, key=lambda p: p[1], reverse=True)[:top_k]


class FixedReranker:
    """Gives every chunk the same score."""

    def __init__(self, score):
        self.score = score

    def rerank(self, query, docs, top_k):
        return [(d, self.score) for d in docs[:top_k]]


class FakeLLM:
    """Returns canned replies. Pass a list to give a different reply on each call (the last one repeats)."""

    def __init__(self, reply="Employees get 24 days [1]."):
        self.replies = [reply] if isinstance(reply, str) else list(reply)
        self.calls = 0
        self.last_messages = None

    @property
    def reply(self):
        return self.replies[-1]

    def _next(self, messages):
        self.last_messages = messages
        text = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return text

    def invoke(self, messages):
        return AIMessage(content=self._next(messages))

    def stream(self, messages):
        words = self._next(messages).split(" ")
        for i, word in enumerate(words):
            yield AIMessageChunk(content=word + (" " if i < len(words) - 1 else ""))


@pytest.fixture
def settings(tmp_path):
    return Settings(index_dir=tmp_path / "index", min_rerank_score=1.0)


@pytest.fixture
def app(settings):
    instance = DocIntel(settings, embeddings=FakeEmbeddings(), reranker=OverlapReranker(), llm=FakeLLM())
    instance.ingest()
    return instance
