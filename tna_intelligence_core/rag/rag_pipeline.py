from __future__ import annotations

"""High-level RAG pipeline wiring embeddings + vector store."""

from typing import Dict, List

from .embedding import EmbeddingProvider
from .vector_store import VectorStore


class RAGPipeline:
    """Provide ingestion + query APIs for downstream agents."""

    def __init__(self, *, embedding_provider: EmbeddingProvider, vector_store: VectorStore) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    async def upsert(self, documents: List[Dict[str, str]]) -> None:
        """Embed and store the provided documents."""
        texts = [doc['text'] for doc in documents]
        embeddings = await self._embedding_provider.embed_documents(texts)
        await self._vector_store.upsert(embeddings, documents)

    async def similarity_search(self, *, query_text: str, top_k: int = 5) -> List[Dict[str, str]]:
        """Return the top_k matches for the provided query text."""
        query_vector = await self._embedding_provider.embed_query(query_text)
        return await self._vector_store.similarity_search(query_vector, top_k)

