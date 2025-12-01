"""RAG (Retrieval-Augmented Generation) module for TNA Intelligence Core."""

from .embeddings import (
    EmbeddingModel,
    get_global_embedding_model,
    create_embedding_model
)
from .vector_store import (
    VectorStore,
    ChromaVectorStore,
    LanceDBVectorStore,
    create_vector_store,
    get_global_vector_store
)
from .retriever import (
    Retriever,
    RetrievalResult,
    create_retriever
)
from .indexer import (
    Indexer,
    Document,
    TextChunker,
    generate_doc_id,
    create_indexer
)

__all__ = [
    # Embeddings
    "EmbeddingModel",
    "get_global_embedding_model",
    "create_embedding_model",
    # Vector Store
    "VectorStore",
    "ChromaVectorStore",
    "LanceDBVectorStore",
    "create_vector_store",
    "get_global_vector_store",
    # Retriever
    "Retriever",
    "RetrievalResult",
    "create_retriever",
    # Indexer
    "Indexer",
    "Document",
    "TextChunker",
    "generate_doc_id",
    "create_indexer",
]
