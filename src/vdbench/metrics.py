from __future__ import annotations


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    if not expected:
        return 1.0
    top = set(retrieved[:k])
    hits = sum(1 for e in expected if e in top)
    return hits / len(expected)
