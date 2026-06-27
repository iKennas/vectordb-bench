from __future__ import annotations

from abc import ABC, abstractmethod


class VectorBackend(ABC):
    name: str

    @abstractmethod
    def insert(self, id_: str, vec: list[float], meta: dict | None = None) -> None:
        ...

    @abstractmethod
    def query(self, vec: list[float], k: int) -> list[str]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...
