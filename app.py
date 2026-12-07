"""Web app: upload files, ask questions, see cited sources.

Run:  uvicorn app:app --port 8000      then open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from docintel.generation import GenerationError
from docintel.loaders import ZIP_BASED, ocr_available
from docintel.store import IndexNotFoundError
from docintel.workspace import (WORKSPACE_ID, WorkspaceManager, access_token, code_matches,
                                safe_filename)

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"
COOKIE = "docintel_ws"
AUTH_COOKIE = "docintel_auth"
MAX_FEEDBACK_BYTES = 2 * 1024 * 1024     # feedback file size cap per workspace


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=8)


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    answer: str = Field(max_length=8000)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)
    cited_chunk_ids: list[str] = Field(default_factory=list, max_length=10)


class LoginRequest(BaseModel):
    code: str = Field(max_length=200)


def answer_to_json(answer) -> dict:
    return {
        "question": answer.question,
        "standalone_question": answer.standalone_question or answer.question,
        "answer": answer.text,
        "answered": answer.answered,
        "llm_called": answer.llm_called,
        "cited": answer.cited,
        "warnings": answer.warnings,
        "sources": [
            {"n": s["n"], "source": s["source"], "location": s["location"], "page": s["page"],
             "chunk_id": s["chunk_id"],
             "score": None if s["score"] is None else round(s["score"], 2),
             "cited": s["n"] in answer.cited,
             "text": s["text"] if len(s["text"]) <= 700 else s["text"][:700].rstrip() + " ..."}
            for s in answer.sources
        ],
    }


def sse(event: dict) -> str:
    """One Server-Sent Event frame."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(manager: WorkspaceManager | None = None) -> FastAPI:
    manager = manager or WorkspaceManager()
    settings = manager.base
    max_bytes = settings.max_upload_mb * 1024 * 1024

    @asynccontextmanager
    async def lifespan(_app):
        removed = manager.cleanup_old()
        if removed:
            log.info("Removed %s unused workspace(s)", len(removed))
        yield

    # The auto-generated /docs pages load scripts from a CDN, which our security
    # header blocks, so they are switched off.
    api = FastAPI(title="Enterprise Document Intelligence", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    @api.middleware("http")
    async def security_headers(request: Request, call_next):
        length = request.headers.get("content-length", "")
        if request.method == "POST" and length.isdigit() and int(length) > max_bytes * 5:
            return Response("Upload too large", status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self'"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def authenticated(request: Request) -> bool:
        if not settings.access_code:
            return True
        given = request.cookies.get(AUTH_COOKIE, "")
        return secrets.compare_digest(given.encode(), access_token(settings).encode())

    def workspace_id(request: Request, response: Response) -> str:
        """Checks the access code (if one is set), then returns this browser's private workspace id."""
        if not authenticated(request):
            raise HTTPException(401, "Access code required.")
        wid = request.cookies.get(COOKIE, "")
        if not WORKSPACE_ID.fullmatch(wid):
            wid = secrets.token_hex(16)
            response.set_cookie(COOKIE, wid, max_age=30 * 24 * 3600, httponly=True,
                                samesite="lax", secure=settings.cookie_secure)
        return wid

    # ---- pages and session ----------------------------------------------
    @api.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB_DIR / "index.html")

    api.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @api.get("/api/session")
    def session(request: Request):
        return {"auth_required": bool(settings.access_code), "authenticated": authenticated(request)}

    @api.post("/api/login")
    def login(body: LoginRequest, request: Request, response: Response):
        client = request.client.host if request.client else "unknown"
        if not manager.login_limiter.allow(client):
            raise HTTPException(429, "Too many attempts. Wait a minute.")
        if not settings.access_code or not code_matches(settings, body.code):
            raise HTTPException(401, "Wrong access code.")
        response.set_cookie(AUTH_COOKIE, access_token(settings), max_age=7 * 24 * 3600,
                            httponly=True, samesite="lax", secure=settings.cookie_secure)
        return {"ok": True}

    # ---- files ----------------------------------------------------------
    @api.get("/api/files")
    def list_files(wid: str = Depends(workspace_id)):
        return {
            "files": manager.app_for(wid).list_files(),
            "limits": {"max_files": settings.max_files, "max_upload_mb": settings.max_upload_mb},
        }

    @api.post("/api/files")
    def upload(files: list[UploadFile] = File(...), wid: str = Depends(workspace_id)):
        app = manager.app_for(wid)
        results = []
        with manager.lock_for(wid):
            for upload_file in files:
                results.append(_save_and_index(app, upload_file, app.settings, max_bytes))
        return {"results": results, "files": app.list_files()}

    @api.delete("/api/files/{name}")
    def delete(name: str, wid: str = Depends(workspace_id)):
        if name != Path(name).name:
            raise HTTPException(400, "Invalid file name")
        with manager.lock_for(wid):
            if not manager.app_for(wid).remove_file(name):
                raise HTTPException(404, "File not found")
        return {"files": manager.app_for(wid).list_files()}

    # ---- questions ------------------------------------------------------
    def check_can_ask(wid: str):
        app = manager.app_for(wid)
        if not app.list_files():
            raise HTTPException(400, "Upload a document first.")
        if not manager.limiter.allow(wid):
            raise HTTPException(429, f"Slow down: at most {settings.questions_per_minute} "
                                     "questions per minute. This protects the free Gemini quota.")
        return app

    @api.post("/api/ask")
    def ask(body: AskRequest, wid: str = Depends(workspace_id)):
        app = check_can_ask(wid)
        history = [t.model_dump() for t in body.history]
        try:
            return answer_to_json(app.ask(body.question.strip(), history))
        except IndexNotFoundError as error:
            raise HTTPException(400, str(error))
        except GenerationError as error:
            limited = "rate limit" in str(error).lower()
            raise HTTPException(429 if limited else 502, str(error))

    @api.post("/api/ask/stream")
    def ask_stream(body: AskRequest, wid: str = Depends(workspace_id)):
        """Server-Sent Events: rewrite (optional), token (many), then done with the full answer."""
        app = check_can_ask(wid)
        history = [t.model_dump() for t in body.history]

        def events():
            try:
                for event in app.ask_stream(body.question.strip(), history):
                    if event["type"] == "done":
                        event = {"type": "done", **answer_to_json(event["answer"])}
                    yield sse(event)
            except IndexNotFoundError as error:
                yield sse({"type": "error", "status": 400, "text": str(error)})
            except GenerationError as error:
                limited = "rate limit" in str(error).lower()
                yield sse({"type": "error", "status": 429 if limited else 502, "text": str(error)})
            except Exception:
                log.exception("Streaming answer failed")
                yield sse({"type": "error", "status": 500, "text": "Something went wrong. Try again."})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---- feedback -------------------------------------------------------
    @api.post("/api/feedback")
    def feedback(body: FeedbackRequest, wid: str = Depends(workspace_id)):
        """Save a thumbs up or down. The cited passages are looked up here, not trusted from the browser."""
        app = manager.app_for(wid)
        path = manager.root_for(wid) / "feedback.jsonl"
        with manager.lock_for(wid):
            if path.exists() and path.stat().st_size > MAX_FEEDBACK_BYTES:
                raise HTTPException(429, "Feedback storage is full for this workspace.")
            record = {
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "question": body.question, "answer": body.answer,
                "rating": body.rating, "comment": body.comment,
                "cited": [{"chunk_id": c.metadata["chunk_id"], "source": c.metadata["source"],
                           "text": c.page_content}
                          for c in app.chunks_by_id(body.cited_chunk_ids)],
            }
            with open(path, "a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"ok": True}

    @api.get("/api/health")
    def health():
        return {"model": settings.gemini_model, "ocr_available": ocr_available(),
                "api_key_set": bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))}

    return api


def _save_and_index(app, upload_file: UploadFile, settings, max_bytes: int) -> dict:
    """Validate one uploaded file, index it, and move it into the workspace."""
    raw_name = upload_file.filename or "file"
    try:
        name = safe_filename(raw_name)
        known = {f["name"] for f in app.list_files()}
        if name not in known and len(known) >= settings.max_files:
            raise ValueError(f"Limit reached: at most {settings.max_files} files per workspace.")

        temp_dir = Path(tempfile.mkdtemp(dir=settings.data_dir.parent))
        try:
            temp_path = temp_dir / name
            size = 0
            with open(temp_path, "wb") as out:
                while chunk := upload_file.file.read(64 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"File is larger than {settings.max_upload_mb} MB.")
                    out.write(chunk)
            if size == 0:
                raise ValueError("The file is empty.")
            suffix = temp_path.suffix.lower()
            with open(temp_path, "rb") as check:
                start = check.read(5)
            if suffix == ".pdf" and start != b"%PDF-":
                raise ValueError("This does not look like a real PDF.")
            if suffix in ZIP_BASED and start[:2] != b"PK":
                raise ValueError(f"This does not look like a real {suffix[1:].upper()} file.")

            info = app.add_file(temp_path)            # reads, chunks, embeds, stores
            shutil.move(str(temp_path), settings.data_dir / name)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
        return {"name": name, "ok": True, "chunks": info["chunks"]}
    except ValueError as error:  # a problem with the file itself: safe to show
        return {"name": raw_name, "ok": False, "error": str(error)}
    except Exception:  # one bad file must not stop the others; keep details in the log
        log.exception("Could not index %s", raw_name)
        return {"name": raw_name, "ok": False, "error": "Could not process this file. It may be damaged."}


app = create_app()