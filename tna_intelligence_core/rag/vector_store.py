from __future__ import annotations

"""Vector store abstractions with a simple in-memory fallback."""

import heapq
from typing import Dict, List, Tuple


class VectorStore:
    """Abstract interface all vector stores must implement."""

    def __init__(self, *, dimension: int) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Return the vector dimension."""
        return self._dimension

    async def upsert(self, embeddings: List[List[float]], documents: List[Dict[str, str]]) -> None:
        """Insert or update embeddings for each document."""
        raise NotImplementedError

    async def similarity_search(self, query_vector: List[float], top_k: int) -> List[Dict[str, str]]:
        """Return the top_k most similar documents."""
        raise NotImplementedError


class ChromaVectorStore(VectorStore):
    """In-memory approximation of a Chroma-like vector store."""

    def __init__(self, *, dimension: int, collection: str = 'default') -> None:
        super().__init__(dimension=dimension)
        self._collection = collection
        self._store: List[Tuple[List[float], Dict[str, str]]] = []

    async def upsert(self, embeddings: List[List[float]], documents: List[Dict[str, str]]) -> None:
        """Persist embeddings for each document in memory."""
        self._store.extend(zip(embeddings, documents))

    async def similarity_search(self, query_vector: List[float], top_k: int) -> List[Dict[str, str]]:
        """Return the k nearest neighbours using cosine similarity."""
        scored = [
            (self._cosine_similarity(query_vector, vector), doc)
            for vector, doc in self._store
        ]
        top = heapq.nlargest(top_k, scored, key=lambda item: item[0])
        return [doc for _, doc in top]

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        numerator = sum(x * y for x, y in zip(a, b))
        denom_a = sum(x * x for x in a) ** 0.5
        denom_b = sum(y * y for y in b) ** 0.5
        if not denom_a or not denom_b:
            return 0.0
        return numerator / (denom_a * denom_b)

