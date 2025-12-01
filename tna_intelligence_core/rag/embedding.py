from __future__ import annotations

"""Embedding provider abstractions."""

import asyncio
from typing import Iterable, List


class EmbeddingProvider:
    """Interface for embedding models (sentence transformers, etc.)."""

    def __init__(self, *, dimension: int = 1536, model_name: str = 'text-embedding-3-large') -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        """Return the embedding vector size."""
        return self._dimension

    async def embed_documents(self, documents: Iterable[str]) -> List[List[float]]:
        """Return embeddings for a batch of documents."""
        raise NotImplementedError

    async def embed_query(self, query: str) -> List[float]:
        """Return an embedding for a query string."""
        raise NotImplementedError


class DefaultEmbeddingProvider(EmbeddingProvider):
    """Minimal embedding provider stub that uses deterministic noise."""

    async def embed_documents(self, documents: Iterable[str]) -> List[List[float]]:
        """Return pseudo-random embeddings suitable for tests."""
        await asyncio.sleep(0)
        return [self._mock_vector(text) for text in documents]

    async def embed_query(self, query: str) -> List[float]:
        """Return a pseudo-random embedding for the query."""
        await asyncio.sleep(0)
        return self._mock_vector(query)

    def _mock_vector(self, text: str) -> List[float]:
        """Generate a deterministic vector from the provided text."""
        seed = sum(ord(char) for char in text) or 1
        return [((seed + idx) % 97) / 97 for idx in range(self.dimension)]

