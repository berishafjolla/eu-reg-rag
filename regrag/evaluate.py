"""Measure whether retrieval finds the article that answers each test question."""
import json
from pathlib import Path


def evaluate(retriever, questions: list[dict], mode: str, k: int = 6) -> dict:
    ranks = []
    for q in questions:
        found = retriever.search(q["question"], k, mode)
        hits = [i for i, p in enumerate(found, 1) if p.law == q["law"] and p.article in q["articles"]]
        ranks.append(hits[0] if hits else None)
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        f"hit@{k}": sum(r is not None for r in ranks) / n,
        "MRR": sum(1 / r for r in ranks if r) / n,
        "missed": [q["question"] for q, r in zip(questions, ranks) if r is None],
    }


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
