"""
RAG (Retrieval-Augmented Generation) components for TNA Intelligence Core.
"""

from .embedding import (
    BaseEmbeddingEngine,
    SentenceTransformerEmbedding,
    create_embedding_engine
)
from .vector_store import (
    BaseVectorStore,
    SearchResult,
    ChromaVectorStore,
    create_vector_store
)
from .chunking import (
    BaseChunkingStrategy,
    FixedSizeChunking,
    SentenceAwareChunking,
    create_chunking_strategy
)

__all__ = [
    "BaseEmbeddingEngine",
    "SentenceTransformerEmbedding",
    "create_embedding_engine",
    "BaseVectorStore",
    "SearchResult",
    "ChromaVectorStore",
    "create_vector_store",
    "BaseChunkingStrategy",
    "FixedSizeChunking",
    "SentenceAwareChunking",
    "create_chunking_strategy",
]
