"""Human-readable labels for where a chunk came from (used in prompts, headers and the UI)."""
from __future__ import annotations


def location(meta: dict) -> str:
    """'page 3', 'slide 4', 'sheet Sales, rows 2-26', plus ' (OCR)' for scanned text. Empty if none."""
    if "sheet" in meta:
        text = f"sheet {meta['sheet']}"
        if meta.get("rows"):
            text += f", rows {meta['rows']}"
    elif "page" in meta:
        unit = "slide" if str(meta.get("source", "")).lower().endswith(".pptx") else "page"
        text = f"{unit} {meta['page']}"
    else:
        text = ""
    if meta.get("ocr"):
        text += " (OCR)"
    return text


def context_header(meta: dict) -> str:
    """A one-line label placed in front of every chunk before it is embedded.

    '[hr_leave_policy.md > Leave Policy > Carry-over]'. Because the file and
    section names become part of the chunk text, both vector search and keyword
    search can match a question such as "carry-over rules" to the right chunk
    even when the chunk body never repeats those words.
    """
    head = meta["source"]
    if meta.get("section"):
        head += " > " + meta["section"]
    place = location(meta)
    if place:
        head += ", " + place
    return f"[{head}]"
