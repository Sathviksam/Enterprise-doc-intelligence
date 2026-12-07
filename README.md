# Enterprise Document Intelligence (Advanced RAG)

Upload your own files and ask questions. The system finds the right passages, then Gemini answers **only from those passages** and cites them as `[1]`, `[2]`. Each citation maps to a file and a page, slide or sheet.

Stack: Python, LangChain, Hugging Face (embeddings + reranker, run locally), ChromaDB, Google Gemini API (free tier), FastAPI.

## What it does

- **File types:** PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), .txt, .md. Scanned PDFs are read with OCR (optional install).
- **Better chunks:** each chunk carries its file and section title (`[file > Section, page 3]`), so searches match headings too.
- **Hybrid search:** ChromaDB vectors + BM25 keywords, merged with Reciprocal Rank Fusion, then a cross-encoder reranker.
- **Grounded answers:** numbered sources, `[n]` citations checked against real sources, "I could not find this in the provided documents." when nothing relevant is found.
- **Follow-up questions:** "and what about sick leave?" is rewritten into a standalone question before searching (shown as "Searched for: ...").
- **Streaming:** the answer appears word by word.
- **Feedback:** Yes / No buttons save the question, answer and cited passages per workspace. `python cli.py feedback-export` turns them into an evaluation set.
- **Private workspaces:** each browser gets its own folder and index (cookie based). Upload size/count limits, file signature checks, rate limit, CSP header.
- **Before sharing:** optional shared `ACCESS_CODE`, automatic deletion of old workspaces, secure-cookie flag.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ocr.txt     # optional: scanned PDFs
copy .env.example .env                  # then put your GOOGLE_API_KEY in .env
python cli.py models                    # shows which Gemini model names your key can use
```

Set `GEMINI_MODEL` in `.env` to a name from that list if the default is rejected.

### Web app
```powershell
uvicorn app:app --port 8000
```
Open http://localhost:8000, drop files, ask questions.

### Command line
```powershell
python cli.py ingest                                   # index everything in data/
python cli.py ask "What does ERR-4021 mean?" --show-scores --all-sources
python cli.py chat                                     # follow-up questions work
python cli.py eval                                     # hit@k / MRR for vector, keyword, hybrid, hybrid+rerank
python cli.py eval --file feedback_out/feedback_questions.json
python cli.py feedback-export                          # thumbs-up/down -> eval files
python cli.py cleanup                                  # delete old workspaces
```

## Web API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/session`, `POST /api/login` | Is an access code needed / log in |
| `GET/POST /api/files`, `DELETE /api/files/{name}` | List, upload, remove files |
| `POST /api/ask` | Answer as one JSON response |
| `POST /api/ask/stream` | Answer streamed (server-sent events: `rewrite`, `token`, `done`, `error`) |
| `POST /api/feedback` | Save a thumbs up/down |
| `GET /api/health` | Model name, OCR available, key set |

## Settings (.env)

See `.env.example`. Main ones: `GOOGLE_API_KEY`, `GEMINI_MODEL`, `MIN_RERANK_SCORE` (default -3.0, a starting guess: run `ask --show-scores` on a good and an unrelated question and set it between the two), `MAX_UPLOAD_MB`, `MAX_FILES`, `QUESTIONS_PER_MINUTE`, `OCR_MAX_PAGES`, `ACCESS_CODE`, `SECRET_KEY`, `COOKIE_SECURE`, `WORKSPACE_TTL_DAYS`.

## Files

| Path | Role |
| --- | --- |
| `app.py`, `web/` | FastAPI server and the web page |
| `cli.py` | Command line |
| `docintel/loaders.py` | Read the six file types, OCR fallback |
| `docintel/chunking.py`, `meta.py` | Section-aware chunks, page/slide/sheet labels |
| `docintel/embeddings.py`, `store.py` | Hugging Face embeddings, ChromaDB |
| `docintel/retrieval.py`, `rerank.py` | BM25 + vector fusion, cross-encoder |
| `docintel/generation.py` | Prompt, Gemini call, streaming, follow-up rewrite, citation check |
| `docintel/pipeline.py` | Ties it together, incremental add/remove file |
| `docintel/workspace.py` | Per-user workspaces, rate limits, access code, cleanup |
| `docintel/feedback.py`, `evaluate.py` | Feedback export, retrieval metrics |
| `tests/` | 84 tests (`python -m pytest`) |

## What was tested, and what was not

| Tested | Not tested (needs your machine) |
| --- | --- |
| All 84 tests pass, using fake embeddings, reranker and Gemini | Downloading the Hugging Face models and real retrieval quality |
| Web UI in a real browser: upload, streaming, citations, follow-ups, feedback, login | Real Gemini calls and the default model name |
| OCR on an image-only PDF | OCR on your Python / Windows setup |
| | `MIN_RERANK_SCORE` calibration |

Sample data in `data/` is tiny, so `eval` numbers on it mean nothing. To measure real quality, use 20+ pages of your own documents and 30+ questions with an `expected_phrase` each. Quote numbers on a resume only after you have measured them yourself.

## Before real users

Code covers: access code, workspace cleanup, limits, secure cookies. It does **not** cover:
- **HTTPS**: put the app behind a reverse proxy (Caddy, nginx) or a host that provides it, and set `COOKIE_SECURE=1`.
- **Real accounts**: `ACCESS_CODE` is one shared password, not per-user login.
- **Privacy**: on the free Gemini tier, Google may use questions and passages to improve its products. Do not use confidential documents; a paid plan is a business decision.
- Run a single server process: rate limits and locks live in memory.
