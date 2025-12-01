"""
Base Vector Store Interface
===========================

Abstract base class for all vector store implementations.

All vector stores must implement:
- add_documents(): Add documents with embeddings
- search(): Similarity search
- delete(): Remove documents
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime
import logging
import uuid

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """
    Document to be stored in vector store.
    
    Represents a chunk of text with metadata for retrieval.
    """
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    
    @classmethod
    def create(
        cls,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        id: Optional[str] = None
    ) -> "Document":
        """
        Create a new document with auto-generated ID.
        
        Args:
            content: Document text content
            metadata: Optional metadata dictionary
            id: Optional custom ID
            
        Returns:
            New Document instance
        """
        return cls(
            id=id or str(uuid.uuid4()),
            content=content,
            metadata=metadata or {}
        )


@dataclass
class SearchResult:
    """
    Result from a vector store search.
    
    Contains the matched document and similarity score.
    """
    document: Document
    score: float
    
    @property
    def content(self) -> str:
        """Get document content."""
        return self.document.content
    
    @property
    def metadata(self) -> Dict[str, Any]:
        """Get document metadata."""
        return self.document.metadata


class BaseVectorStore(ABC):
    """
    Abstract base class for vector stores.
    
    Provides a consistent interface for:
    - Adding documents
    - Similarity search
    - Document management
    - Collection management
    """
    
    def __init__(self, config: Any):
        """
        Initialize the vector store.
        
        Args:
            config: Vector store configuration
        """
        self.config = config
        self._initialized = False
    
    @property
    def is_initialized(self) -> bool:
        """Check if vector store is initialized."""
        return self._initialized
    
    @abstractmethod
    async def initialize(self) -> None:
        """
        Initialize the vector store connection.
        
        Creates collections/tables if they don't exist.
        """
        pass
    
    @abstractmethod
    async def close(self) -> None:
        """Close the vector store connection."""
        pass
    
    @abstractmethod
    async def add_documents(
        self,
        documents: List[Document],
        embeddings: Optional[List[List[float]]] = None
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of documents to add
            embeddings: Pre-computed embeddings (optional)
            
        Returns:
            List of document IDs
        """
        pass
    
    @abstractmethod
    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of SearchResult ordered by similarity
        """
        pass
    
    @abstractmethod
    async def delete(
        self,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Delete documents from the vector store.
        
        Args:
            ids: Document IDs to delete
            filter: Metadata filter for deletion
            
        Returns:
            Number of deleted documents
        """
        pass
    
    @abstractmethod
    async def get(
        self,
        ids: List[str]
    ) -> List[Optional[Document]]:
        """
        Get documents by ID.
        
        Args:
            ids: List of document IDs
            
        Returns:
            List of documents (None for missing IDs)
        """
        pass
    
    async def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Convenience method to add texts.
        
        Args:
            texts: List of text contents
            metadatas: Optional list of metadata dicts
            ids: Optional list of IDs
            
        Returns:
            List of document IDs
        """
        documents = []
        for i, text in enumerate(texts):
            doc = Document.create(
                content=text,
                metadata=metadatas[i] if metadatas else {},
                id=ids[i] if ids else None
            )
            documents.append(doc)
        
        return await self.add_documents(documents)
    
    async def similarity_search(
        self,
        query: str,
        embedding_fn: callable,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search using a query string.
        
        Args:
            query: Query text
            embedding_fn: Function to embed the query
            top_k: Number of results
            filter: Optional metadata filter
            
        Returns:
            List of SearchResult
        """
        query_embedding = await embedding_fn(query)
        return await self.search(query_embedding, top_k=top_k, filter=filter)
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
    
    @abstractmethod
    async def count(self) -> int:
        """
        Get the number of documents in the store.
        
        Returns:
            Document count
        """
        pass
    
    async def clear(self) -> int:
        """
        Clear all documents from the store.
        
        Returns:
            Number of deleted documents
        """
        count = await self.count()
        await self.delete()
        return count
