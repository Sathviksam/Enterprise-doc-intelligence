"""Step 1: read files into LangChain Documents (PDF, Word, PowerPoint, Excel, text, markdown)."""
from __future__ import annotations

import logging
import os
import re
import threading
from importlib.util import find_spec
from itertools import islice
from pathlib import Path

from langchain_core.documents import Document

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".txt", ".md", ".docx", ".pptx", ".xlsx"}
ZIP_BASED = {".docx", ".pptx", ".xlsx"}          # these files start with the bytes "PK"

OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "30"))   # OCR is slow, so scanned PDFs are capped
XLSX_BLOCK_ROWS = 25       # spreadsheet rows per chunk-group, each repeated with its column names
XLSX_MAX_ROWS = 5000       # rows read per sheet

_ocr_engine = None
_ocr_lock = threading.Lock()


# ---------------------------------------------------------------- OCR
def ocr_available() -> bool:
    """True if `pip install -r requirements-ocr.txt` has been done."""
    return all(find_spec(name) for name in ("rapidocr_onnxruntime", "pypdfium2", "numpy"))


def _ocr_pdf_page(path: Path, index: int) -> str:
    """Render one PDF page to an image and read the text from it."""
    global _ocr_engine
    import numpy as np
    import pypdfium2
    from rapidocr_onnxruntime import RapidOCR

    with _ocr_lock:                     # the OCR engine is not safe to share between threads
        if _ocr_engine is None:
            _ocr_engine = RapidOCR()
        pdf = pypdfium2.PdfDocument(str(path))
        try:
            image = pdf[index].render(scale=2).to_pil().convert("RGB")
            result, _ = _ocr_engine(np.array(image))
        finally:
            pdf.close()
    return "\n".join(line[1] for line in (result or []))


# ---------------------------------------------------------------- one loader per format
def _load_pdf(path: Path, source: str) -> list[Document]:
    from pypdf import PdfReader

    documents, ocr_used, skipped = [], 0, 0
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = page.extract_text() or ""
        scanned = False
        if not text.strip():
            if ocr_available() and ocr_used < OCR_MAX_PAGES:
                text, scanned, ocr_used = _ocr_pdf_page(path, number - 1), True, ocr_used + 1
            else:
                skipped += 1
        if not text.strip():
            continue
        meta = {"source": source, "page": number}
        if scanned:
            meta["ocr"] = True
        documents.append(Document(page_content=text, metadata=meta))
    if skipped:
        log.warning("%s: %s page(s) had no text and were skipped (OCR unavailable or page limit reached)",
                    source, skipped)
    return documents


def _load_docx(path: Path, source: str) -> list[Document]:
    """Word file to text. Heading styles become '#' lines so sections can be detected later."""
    from docx import Document as WordDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    word = WordDocument(str(path))
    lines: list[str] = []
    for child in word.element.body.iterchildren():
        if child.tag.endswith("}p"):
            paragraph = Paragraph(child, word)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            heading = re.match(r"Heading (\d)", style)
            if heading:
                lines.append("#" * int(heading.group(1)) + " " + text)
            elif style == "Title":
                lines.append("# " + text)
            else:
                lines.append(text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, word).rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = cell.text.strip().replace("\n", " ")
                    if not cells or cells[-1] != value:      # merged cells repeat their value
                        cells.append(value)
                if any(cells):
                    lines.append(" | ".join(cells))
    text = "\n\n".join(lines)
    return [Document(page_content=text, metadata={"source": source})] if text.strip() else []


def _slide_texts(shape, out: list[str]) -> None:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for inner in shape.shapes:
            _slide_texts(inner, out)
        return
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        text = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
        if text:
            out.append(text)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            out.append(" | ".join(cell.text.strip() for cell in row.cells))


def _load_pptx(path: Path, source: str) -> list[Document]:
    """One Document per slide: the slide title, its text and tables, and the speaker notes."""
    from pptx import Presentation

    documents = []
    for number, slide in enumerate(Presentation(str(path)).slides, start=1):
        title = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = slide.shapes.title.text_frame.text.strip()
        parts: list[str] = []
        for shape in slide.shapes:
            _slide_texts(shape, parts)
        if title and title in parts:
            parts.remove(title)
        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
        text = (f"# {title}\n" if title else "") + "\n".join(parts)
        if notes:
            text += f"\n\nSpeaker notes: {notes}"
        if text.strip():
            documents.append(Document(page_content=text, metadata={"source": source, "page": number}))
    return documents


def _load_xlsx(path: Path, source: str) -> list[Document]:
    """Spreadsheet rows as 'Column: value' lines, in blocks of rows.

    Every block is a separate Document, so a question about row 200 still sees the
    column names. The first non-empty row of each sheet is treated as the header.
    """
    from openpyxl import load_workbook

    workbook = load_workbook(str(path), read_only=True, data_only=True)
    documents = []
    try:
        for sheet in workbook.worksheets:
            numbered = []
            for row_number, values in enumerate(
                    islice(sheet.iter_rows(values_only=True), XLSX_MAX_ROWS + 1), start=1):
                cells = ["" if v is None else str(v).strip() for v in values]
                if any(cells):
                    numbered.append((row_number, cells))
            if len(numbered) < 2:
                continue
            labels = [h or f"column {i + 1}" for i, h in enumerate(numbered[0][1])]
            body = numbered[1:]
            for start in range(0, len(body), XLSX_BLOCK_ROWS):
                block = body[start:start + XLSX_BLOCK_ROWS]
                lines = []
                for _, cells in block:
                    pairs = [f"{labels[i] if i < len(labels) else f'column {i + 1}'}: {v}"
                             for i, v in enumerate(cells) if v]
                    lines.append(" | ".join(pairs))
                rows = f"{block[0][0]}-{block[-1][0]}"
                documents.append(Document(
                    page_content="\n".join(lines),
                    metadata={"source": source, "sheet": sheet.title, "rows": rows},
                ))
    finally:
        workbook.close()
    return documents


def _load_text(path: Path, source: str) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [Document(page_content=text, metadata={"source": source})] if text.strip() else []


_LOADERS = {
    ".pdf": _load_pdf, ".docx": _load_docx, ".pptx": _load_pptx, ".xlsx": _load_xlsx,
    ".txt": _load_text, ".md": _load_text,
}


def load_file(path: Path, source: str) -> list[Document]:
    """Read one file. `source` is the name shown in citations.

    Returns an empty list if the file has no readable text.
    """
    loader = _LOADERS.get(path.suffix.lower())
    return loader(path, source) if loader else []


def load_documents(data_dir: Path) -> list[Document]:
    """Read every supported file under a folder (used by `python cli.py ingest`)."""
    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            documents.extend(load_file(path, path.relative_to(data_dir).as_posix()))
    return documents
