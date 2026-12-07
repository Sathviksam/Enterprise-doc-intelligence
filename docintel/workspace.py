"""One private workspace per browser: its own files, its own index."""
from __future__ import annotations

import hashlib
import hmac
import re
import shutil
import threading
import time
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .embeddings import get_embeddings
from .loaders import SUPPORTED
from .pipeline import DocIntel
from .rerank import CrossEncoderReranker

WORKSPACE_ID = re.compile(r"[0-9a-f]{32}")
LAST_USED = ".last_used"


def safe_filename(raw: str) -> str:
    """Turn an uploaded file name into one that is safe to store.

    Drops any folder part (blocks '../../x'), replaces odd characters, keeps the
    extension, and refuses types we cannot read.
    """
    name = Path(raw.replace("\\", "/")).name.strip()
    name = re.sub(r"[^\w.\- ()]", "_", name)[-100:].strip(" .")
    suffix = Path(name).suffix.lower()
    if not name or suffix not in SUPPORTED:
        allowed = ", ".join(sorted(SUPPORTED))
        raise ValueError(f"Unsupported file type. Allowed: {allowed}")
    return name


def access_token(settings: Settings) -> str:
    """The value of the login cookie: a signature that only this server can make."""
    return hmac.new(settings.secret_key.encode(), b"docintel-access", hashlib.sha256).hexdigest()


def code_matches(settings: Settings, given: str) -> bool:
    return hmac.compare_digest(given.encode(), settings.access_code.encode())


class RateLimiter:
    """Allow at most `limit` calls per `window` seconds for each key."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window = limit, window
        self._calls: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            calls = self._calls[key]
            while calls and now - calls[0] > self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return False
            calls.append(now)
            return True


class WorkspaceManager:
    """Creates one DocIntel per workspace and shares the heavy models between them."""

    def __init__(self, base: Settings | None = None, embeddings=None, reranker=None, llm=None):
        self.base = base or Settings()
        self._embeddings = embeddings
        self._reranker = reranker
        self._llm = llm
        self._apps: dict[str, DocIntel] = {}
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._touched: dict[str, float] = {}
        self._guard = threading.Lock()
        self.limiter = RateLimiter(self.base.questions_per_minute)
        self.login_limiter = RateLimiter(5)

    def _shared_embeddings(self):
        with self._guard:
            if self._embeddings is None:
                self._embeddings = get_embeddings(self.base.embedding_model)
            return self._embeddings

    def _shared_reranker(self):
        with self._guard:
            if self._reranker is None:
                self._reranker = CrossEncoderReranker(self.base.reranker_model)
            return self._reranker

    def root_for(self, workspace_id: str) -> Path:
        if not WORKSPACE_ID.fullmatch(workspace_id):
            raise ValueError("Invalid workspace id")
        return self.base.workspaces_dir / workspace_id

    def app_for(self, workspace_id: str) -> DocIntel:
        root = self.root_for(workspace_id)
        self._touch(workspace_id, root)
        with self._guard:
            cached = self._apps.get(workspace_id)
        if cached:
            return cached
        settings = replace(self.base, data_dir=root / "files", index_dir=root / "index")
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        app = DocIntel(settings, embeddings=self._shared_embeddings(),
                       reranker=self._shared_reranker(), llm=self._llm)
        with self._guard:
            return self._apps.setdefault(workspace_id, app)

    def lock_for(self, workspace_id: str) -> threading.Lock:
        """Held while a workspace's files or index change, so two uploads cannot clash."""
        with self._guard:
            return self._locks[workspace_id]

    # ---- cleanup of abandoned workspaces ---------------------------------
    def _touch(self, workspace_id: str, root: Path) -> None:
        """Remember when the workspace was last used (at most once a minute)."""
        now = time.time()
        with self._guard:
            if now - self._touched.get(workspace_id, 0) < 60:
                return
            self._touched[workspace_id] = now
        root.mkdir(parents=True, exist_ok=True)
        (root / LAST_USED).touch()

    def cleanup_old(self) -> list[str]:
        """Delete workspaces unused for `workspace_ttl_days`. Run it at startup or from cron.

        Returns the ids that were removed. A TTL of 0 keeps everything.
        """
        ttl = self.base.workspace_ttl_days
        base = self.base.workspaces_dir
        if ttl <= 0 or not base.exists():
            return []
        cutoff = time.time() - ttl * 86400
        removed = []
        for folder in base.iterdir():
            if not (folder.is_dir() and WORKSPACE_ID.fullmatch(folder.name)):
                continue
            with self._guard:
                if folder.name in self._apps:      # in use by this running process
                    continue
            marker = folder / LAST_USED
            stamp = marker.stat().st_mtime if marker.exists() else folder.stat().st_mtime
            if stamp < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(folder.name)
        return removed
