"""Measure retrieval quality, so claims like "improved relevance" have numbers behind them."""
from __future__ import annotations

import json
from pathlib import Path

from .pipeline import ALL_MODES, DocIntel


def load_questions(path: Path) -> list[dict]:
    """Each item: {"question": "...", "expected_phrase": "text that must appear in the right chunk"}."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(app: DocIntel, questions: list[dict], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, dict]:
    """For every retrieval mode, compute hit@k and MRR.

    hit@k = share of questions where a chunk containing the expected phrase is in the top k.
    MRR   = average of 1 / (rank of the first correct chunk), 0 if none was found.
    """
    k_max = max(ks)
    results: dict[str, dict] = {}
    for mode in ALL_MODES:
        ranks: list[int | None] = []
        for item in questions:
            phrase = item["expected_phrase"].lower()
            hits = app.retrieve(item["question"], mode, k=k_max)
            rank = next((i for i, (doc, _) in enumerate(hits, start=1)
                         if phrase in doc.page_content.lower()), None)
            ranks.append(rank)
        n = len(ranks)
        metrics = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in ks}
        metrics["mrr"] = sum(1 / r for r in ranks if r) / n
        results[mode] = metrics
    return results


def format_table(results: dict[str, dict]) -> str:
    columns = list(next(iter(results.values())).keys())
    lines = ["mode".ljust(15) + "".join(c.rjust(9) for c in columns)]
    for mode, metrics in results.items():
        lines.append(mode.ljust(15) + "".join(f"{metrics[c]:9.2f}" for c in columns))
    return "\n".join(lines)
