"""Turn thumbs up/down from the web app into an evaluation set."""
from __future__ import annotations

import json
from pathlib import Path


def _marker_phrase(chunk_text: str) -> str:
    """A short piece from the middle of a chunk. It identifies the chunk in `evaluate`.

    The middle is used because chunk edges overlap with their neighbours. The header
    line is skipped. The phrase is an exact slice of the chunk, so it always matches.
    """
    body = chunk_text.split("\n", 1)[1] if chunk_text.startswith("[") and "\n" in chunk_text else chunk_text
    middle = len(body) // 2
    phrase = body[max(0, middle - 40): middle + 40].strip()
    return phrase if len(phrase) >= 15 else body.strip()[:80]


def export_feedback(workspaces_dir: Path, out_dir: Path) -> dict:
    """Read every workspace's feedback.jsonl and write two files into `out_dir`.

    feedback_questions.json  thumbs-up answers as {question, expected_phrase, source}.
                             Same format as questions.json, so `cli.py eval --file` can use it.
    feedback_to_review.json  thumbs-down answers, for you to read and fix by hand.
    """
    records = []
    for path in sorted(workspaces_dir.glob("*/feedback.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    good, review, seen = [], [], set()
    for record in records:
        key = record["question"].strip().lower()
        if record["rating"] == "down":
            review.append({"question": record["question"], "answer": record["answer"],
                           "comment": record.get("comment", "")})
        elif record["cited"] and key not in seen:
            seen.add(key)
            first = record["cited"][0]
            good.append({"question": record["question"],
                         "expected_phrase": _marker_phrase(first["text"]),
                         "source": first["source"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "feedback_questions.json").write_text(
        json.dumps(good, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "feedback_to_review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"records": len(records), "thumbs_up_exported": len(good), "thumbs_down": len(review)}
