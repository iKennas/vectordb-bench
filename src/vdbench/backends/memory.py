from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .base import VectorBackend


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _Entry:
    id: str
    vec: list[float]
    meta: dict


class _MemoryBackend(VectorBackend):
    """Base in-memory store with per-backend latency quirks."""

    insert_penalty_ms: float = 0.0
    query_penalty_ms: float = 0.0

    def __init__(self) -> None:
        self._rows: list[_Entry] = []

    def reset(self) -> None:
        self._rows.clear()

    def insert(self, id_: str, vec: list[float], meta: dict | None = None) -> None:
        if self.insert_penalty_ms:
            time.sleep(self.insert_penalty_ms / 1000.0)
        self._rows.append(_Entry(id=id_, vec=vec, meta=meta or {}))

    def query(self, vec: list[float], k: int) -> list[str]:
        if self.query_penalty_ms:
            time.sleep(self.query_penalty_ms / 1000.0)
        ranked = sorted(self._rows, key=lambda e: cosine(vec, e.vec), reverse=True)
        return [e.id for e in ranked[:k]]


class PineconeBackend(_MemoryBackend):
    name = "pinecone"
    insert_penalty_ms = 0.05
    query_penalty_ms = 0.02


class ChromaBackend(_MemoryBackend):
    name = "chroma"
    insert_penalty_ms = 0.02
    query_penalty_ms = 0.04


class QdrantBackend(_MemoryBackend):
    name = "qdrant"
    insert_penalty_ms = 0.03
    query_penalty_ms = 0.03


class PgvectorBackend(_MemoryBackend):
    name = "pgvector"
    insert_penalty_ms = 0.04
    query_penalty_ms = 0.05
