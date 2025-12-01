"""
Vector database abstraction for RAG pipeline.
Supports Chroma, LanceDB, Milvus, etc.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class SearchResult:
    """Search result from vector store."""
    id: str
    content: str
    metadata: Dict[str, Any]
    score: float


class BaseVectorStore(ABC):
    """
    Base interface for vector stores.
    
    All vector stores must implement:
    - Adding documents
    - Searching similar documents
    - Batch operations
    - Metadata filtering
    """
    
    @abstractmethod
    async def add(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents to vector store.
        
        Args:
            texts: List of text documents
            embeddings: Pre-computed embeddings (shape: [len(texts), dim])
            metadatas: Optional metadata for each document
            ids: Optional document IDs
            
        Returns:
            List of document IDs
        """
        pass
    
    @abstractmethod
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of SearchResult objects
        """
        pass
    
    @abstractmethod
    async def delete(self, ids: List[str]) -> None:
        """
        Delete documents by IDs.
        
        Args:
            ids: List of document IDs to delete
        """
        pass
    
    @abstractmethod
    async def get_collection_size(self) -> int:
        """Get number of documents in collection."""
        pass


class ChromaVectorStore(BaseVectorStore):
    """
    Chroma vector store implementation.
    
    Uses ChromaDB for persistent vector storage.
    """
    
    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "tna_intelligence",
        distance_metric: str = "cosine"
    ):
        """
        Initialize Chroma vector store.
        
        Args:
            persist_directory: Directory to persist data
            collection_name: Collection name
            distance_metric: Distance metric (cosine, l2, ip)
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.distance_metric = distance_metric
        self.client = None
        self.collection = None
    
    async def _ensure_connected(self):
        """Ensure Chroma client and collection are initialized."""
        if self.collection is None:
            import asyncio
            import chromadb
            from chromadb.config import Settings
            
            loop = asyncio.get_event_loop()
            
            # Initialize client
            self.client = await loop.run_in_executor(
                None,
                lambda: chromadb.PersistentClient(
                    path=self.persist_directory,
                    settings=Settings(anonymized_telemetry=False)
                )
            )
            
            # Get or create collection
            self.collection = await loop.run_in_executor(
                None,
                lambda: self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": self.distance_metric}
                )
            )
    
    async def add(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Add documents to Chroma."""
        await self._ensure_connected()
        
        import asyncio
        loop = asyncio.get_event_loop()
        
        # Generate IDs if not provided
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in texts]
        
        # Convert embeddings to list
        embeddings_list = embeddings.tolist()
        
        # Add to collection
        await loop.run_in_executor(
            None,
            lambda: self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                documents=texts,
                metadatas=metadatas or [{}] * len(texts)
            )
        )
        
        return ids
    
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search Chroma collection."""
        await self._ensure_connected()
        
        import asyncio
        loop = asyncio.get_event_loop()
        
        # Convert embedding to list
        query_embedding_list = query_embedding.tolist()
        
        # Search
        results = await loop.run_in_executor(
            None,
            lambda: self.collection.query(
                query_embeddings=[query_embedding_list],
                n_results=top_k,
                where=filter
            )
        )
        
        # Format results
        search_results = []
        if results["ids"] and len(results["ids"][0]) > 0:
            for i, doc_id in enumerate(results["ids"][0]):
                search_results.append(SearchResult(
                    id=doc_id,
                    content=results["documents"][0][i] if results["documents"] else "",
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                    score=1.0 - results["distances"][0][i] if results["distances"] else 0.0
                ))
        
        return search_results
    
    async def delete(self, ids: List[str]) -> None:
        """Delete documents from Chroma."""
        await self._ensure_connected()
        
        import asyncio
        loop = asyncio.get_event_loop()
        
        await loop.run_in_executor(
            None,
            lambda: self.collection.delete(ids=ids)
        )
    
    async def get_collection_size(self) -> int:
        """Get collection size."""
        await self._ensure_connected()
        
        import asyncio
        loop = asyncio.get_event_loop()
        
        count = await loop.run_in_executor(
            None,
            lambda: self.collection.count()
        )
        
        return count


def create_vector_store(config: dict) -> BaseVectorStore:
    """
    Factory function to create vector store.
    
    Args:
        config: Vector store configuration
        
    Returns:
        Vector store instance
    """
    provider = config.get("provider", "chroma").lower()
    
    if provider == "chroma":
        return ChromaVectorStore(
            persist_directory=config.get("persist_directory", "./data/vector_db"),
            collection_name=config.get("collection_name", "tna_intelligence"),
            distance_metric=config.get("distance_metric", "cosine")
        )
    else:
        raise ValueError(f"Unsupported vector store provider: {provider}")
