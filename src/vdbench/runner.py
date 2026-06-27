from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .backends import BACKENDS
from .metrics import recall_at_k


@dataclass
class BackendResult:
    backend: str
    insert_ms: float
    recall_at_k: float
    avg_query_ms: float
    queries: int


@dataclass
class BenchReport:
    dataset: str
    k: int
    results: list[BackendResult] = None  # type: ignore[assignment]

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "k": self.k,
            "results": [asdict(r) for r in self.results],
        }


def load_dataset(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_benchmark(dataset_path: str | Path, backends: list[str] | None = None) -> BenchReport:
    data = load_dataset(dataset_path)
    k = int(data.get("k", 5))
    names = backends or list(BACKENDS.keys())
    results: list[BackendResult] = []

    for name in names:
        cls = BACKENDS[name]
        backend = cls()
        backend.reset()

        t0 = time.perf_counter()
        for row in data["vectors"]:
            backend.insert(row["id"], row["vec"], row.get("meta"))
        insert_ms = (time.perf_counter() - t0) * 1000.0

        recalls: list[float] = []
        query_times: list[float] = []
        for q in data["queries"]:
            t1 = time.perf_counter()
            ids = backend.query(q["vec"], k)
            query_times.append((time.perf_counter() - t1) * 1000.0)
            recalls.append(recall_at_k(ids, q["expect"], k))

        results.append(
            BackendResult(
                backend=name,
                insert_ms=round(insert_ms, 2),
                recall_at_k=round(sum(recalls) / len(recalls), 4),
                avg_query_ms=round(sum(query_times) / len(query_times), 3),
                queries=len(data["queries"]),
            )
        )

    return BenchReport(dataset=str(dataset_path), k=k, results=results)
