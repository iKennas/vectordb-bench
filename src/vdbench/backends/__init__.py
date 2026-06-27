from .base import VectorBackend
from .memory import ChromaBackend, PgvectorBackend, PineconeBackend, QdrantBackend

BACKENDS: dict[str, type[VectorBackend]] = {
    "pinecone": PineconeBackend,
    "chroma": ChromaBackend,
    "qdrant": QdrantBackend,
    "pgvector": PgvectorBackend,
}

__all__ = ["BACKENDS", "VectorBackend"]
