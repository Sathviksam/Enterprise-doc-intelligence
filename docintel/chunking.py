"""Step 2: cut documents into chunks, each labelled with its file and section."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .meta import context_header

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ALL_CAPS = re.compile(r"^[A-Z][A-Z0-9 ,&/()\-:']{2,60}$")

MARKDOWN_LIKE = {".md", ".docx", ".pptx"}   # loaders write headings as '#' lines
CAPS_HEADINGS = {".txt"}                     # plain text: a line in ALL CAPS starts a section


def _markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Split at '#' headings. A section's title is its heading path: 'Policy > Leave > Carry-over'."""
    sections: list[tuple[str | None, str]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    title: str | None = None
    in_code = False

    def flush():
        body = "\n".join(current).strip()
        if body:
            sections.append((title, body))

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            current = []
            level = len(match.group(1))
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, match.group(2).strip())]
            title = " > ".join(t for _, t in stack)
        current.append(line)
    flush()
    return sections


def _caps_sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, str]] = []
    current: list[str] = []
    title: str | None = None

    def flush():
        body = "\n".join(current).strip()
        if body:
            sections.append((title, body))

    for line in text.splitlines():
        stripped = line.strip()
        if _ALL_CAPS.match(stripped) and not stripped.endswith("."):
            flush()
            current = []
            title = stripped.title()
        current.append(line)
    flush()
    return sections


def _sections(text: str, source: str) -> list[tuple[str | None, str]]:
    suffix = Path(source).suffix.lower()
    if suffix in MARKDOWN_LIKE:
        return _markdown_sections(text)
    if suffix in CAPS_HEADINGS:
        return _caps_sections(text)
    return [(None, text)]


def _place(meta: dict) -> str:
    if "page" in meta:
        return f"p{meta['page']}"
    if "sheet" in meta:
        return f"{meta['sheet']}-r{meta.get('rows', '')}"
    return "doc"


def split_documents(
    documents: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Split each document by section, then by size, and label every chunk.

    Each chunk's text starts with a header line such as
    '[expense_policy.md > Travel and Expense Policy > Approvals]'. Its metadata gets
    `section` and a stable `chunk_id` such as 'expense_policy.md::doc::2'.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: list[Document] = []
    counters: dict[tuple, int] = defaultdict(int)

    for document in documents:
        for section, text in _sections(document.page_content, document.metadata["source"]):
            for piece in splitter.split_text(text):
                meta = dict(document.metadata)
                if section:
                    meta["section"] = section
                key = (meta["source"], meta.get("page"), meta.get("sheet"), meta.get("rows"))
                number = counters[key]
                counters[key] += 1
                meta["chunk_id"] = f"{meta['source']}::{_place(meta)}::{number}"
                chunks.append(Document(page_content=f"{context_header(meta)}\n{piece}", metadata=meta))
    return chunks
