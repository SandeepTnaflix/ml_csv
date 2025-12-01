"""
Vector store interface and implementations.

Supports multiple vector database backends:
- ChromaDB (default, serverless)
- LanceDB (high-performance)
- Milvus (production-scale)
"""

from typing import List, Dict, Any, Optional, Union
from abc import ABC, abstractmethod
import numpy as np


class VectorStore(ABC):
    """
    Abstract base class for vector stores.
    
    All vector store implementations must implement this interface.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize vector store.
        
        Args:
            config: Store-specific configuration
        """
        self.config = config
        self.collection_name = config.get('collection_name', 'default')
    
    @abstractmethod
    async def connect(self) -> None:
        """Connect to vector store."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from vector store."""
        pass
    
    @abstractmethod
    async def create_collection(
        self,
        name: str,
        dimension: int,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Create a new collection.
        
        Args:
            name: Collection name
            dimension: Embedding dimension
            metadata: Optional collection metadata
        """
        pass
    
    @abstractmethod
    async def add(
        self,
        ids: List[str],
        embeddings: Union[List[List[float]], np.ndarray],
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add vectors to collection.
        
        Args:
            ids: Unique IDs for each vector
            embeddings: List of embedding vectors
            documents: Optional original documents
            metadatas: Optional metadata for each vector
        """
        pass
    
    @abstractmethod
    async def search(
        self,
        query_embedding: Union[List[float], np.ndarray],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of results with id, score, document, metadata
        """
        pass
    
    @abstractmethod
    async def delete(
        self,
        ids: List[str]
    ) -> None:
        """
        Delete vectors by IDs.
        
        Args:
            ids: List of IDs to delete
        """
        pass
    
    @abstractmethod
    async def update(
        self,
        ids: List[str],
        embeddings: Optional[Union[List[List[float]], np.ndarray]] = None,
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Update existing vectors.
        
        Args:
            ids: IDs to update
            embeddings: New embeddings (optional)
            documents: New documents (optional)
            metadatas: New metadata (optional)
        """
        pass
    
    @abstractmethod
    async def count(self) -> int:
        """
        Get total number of vectors in collection.
        
        Returns:
            Vector count
        """
        pass
    
    @abstractmethod
    async def get(
        self,
        ids: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Get vectors by IDs.
        
        Args:
            ids: List of IDs to retrieve
            
        Returns:
            List of vectors with metadata
        """
        pass


class ChromaVectorStore(VectorStore):
    """
    ChromaDB vector store implementation.
    
    ChromaDB is a lightweight, serverless vector database
    perfect for development and medium-scale deployments.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.path = config.get('path', './data/vector_db')
        self.client = None
        self.collection = None
    
    async def connect(self) -> None:
        """Connect to ChromaDB."""
        import chromadb
        from chromadb.config import Settings
        
        chroma_config = self.config.get('chroma', {})
        
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=self.path,
            anonymized_telemetry=chroma_config.get('anonymized_telemetry', False)
        ))
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except Exception:
            # Collection doesn't exist, will be created when needed
            pass
    
    async def disconnect(self) -> None:
        """Disconnect (persist data)."""
        if self.client:
            # ChromaDB auto-persists, just clear references
            self.collection = None
            self.client = None
    
    async def create_collection(
        self,
        name: str,
        dimension: int,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create collection."""
        if not self.client:
            raise RuntimeError("Not connected to ChromaDB")
        
        self.collection = self.client.create_collection(
            name=name,
            metadata=metadata or {}
        )
        self.collection_name = name
    
    async def add(
        self,
        ids: List[str],
        embeddings: Union[List[List[float]], np.ndarray],
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Add vectors to collection."""
        if not self.collection:
            await self.create_collection(self.collection_name, len(embeddings[0]))
        
        # Convert numpy array to list if needed
        if isinstance(embeddings, np.ndarray):
            embeddings = embeddings.tolist()
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
    
    async def search(
        self,
        query_embedding: Union[List[float], np.ndarray],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        if not self.collection:
            return []
        
        # Convert numpy to list if needed
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'score': 1.0 - results['distances'][0][i],  # Convert distance to similarity
                'document': results['documents'][0][i] if results['documents'] else None,
                'metadata': results['metadatas'][0][i] if results['metadatas'] else {}
            })
        
        return formatted_results
    
    async def delete(self, ids: List[str]) -> None:
        """Delete vectors by IDs."""
        if self.collection:
            self.collection.delete(ids=ids)
    
    async def update(
        self,
        ids: List[str],
        embeddings: Optional[Union[List[List[float]], np.ndarray]] = None,
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Update vectors."""
        if not self.collection:
            return
        
        update_kwargs = {'ids': ids}
        
        if embeddings is not None:
            if isinstance(embeddings, np.ndarray):
                embeddings = embeddings.tolist()
            update_kwargs['embeddings'] = embeddings
        
        if documents is not None:
            update_kwargs['documents'] = documents
        
        if metadatas is not None:
            update_kwargs['metadatas'] = metadatas
        
        self.collection.update(**update_kwargs)
    
    async def count(self) -> int:
        """Get vector count."""
        if not self.collection:
            return 0
        return self.collection.count()
    
    async def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get vectors by IDs."""
        if not self.collection:
            return []
        
        results = self.collection.get(ids=ids)
        
        formatted_results = []
        for i in range(len(results['ids'])):
            formatted_results.append({
                'id': results['ids'][i],
                'document': results['documents'][i] if results['documents'] else None,
                'metadata': results['metadatas'][i] if results['metadatas'] else {},
                'embedding': results['embeddings'][i] if results.get('embeddings') else None
            })
        
        return formatted_results


class LanceDBVectorStore(VectorStore):
    """
    LanceDB vector store implementation.
    
    LanceDB is a high-performance vector database built on Lance format.
    Great for large-scale deployments.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.path = config.get('path', './data/vector_db')
        self.db = None
        self.table = None
    
    async def connect(self) -> None:
        """Connect to LanceDB."""
        import lancedb
        
        self.db = lancedb.connect(self.path)
        
        # Try to open existing table
        try:
            self.table = self.db.open_table(self.collection_name)
        except Exception:
            # Table doesn't exist yet
            pass
    
    async def disconnect(self) -> None:
        """Disconnect."""
        self.table = None
        self.db = None
    
    async def create_collection(
        self,
        name: str,
        dimension: int,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create table."""
        # LanceDB creates tables on first insert
        self.collection_name = name
    
    async def add(
        self,
        ids: List[str],
        embeddings: Union[List[List[float]], np.ndarray],
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Add vectors."""
        import pyarrow as pa
        
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings)
        
        # Prepare data
        data = {
            'id': ids,
            'vector': embeddings.tolist(),
        }
        
        if documents:
            data['document'] = documents
        
        if metadatas:
            # Flatten metadata into columns
            for key in metadatas[0].keys():
                data[key] = [m.get(key) for m in metadatas]
        
        # Create or append to table
        if self.table is None:
            self.table = self.db.create_table(self.collection_name, data)
        else:
            self.table.add(data)
    
    async def search(
        self,
        query_embedding: Union[List[float], np.ndarray],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search vectors."""
        if not self.table:
            return []
        
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        # Execute search
        results = self.table.search(query_embedding).limit(top_k)
        
        if filter:
            # Apply filters
            where_clause = " AND ".join([f"{k} = '{v}'" for k, v in filter.items()])
            results = results.where(where_clause)
        
        results = results.to_list()
        
        # Format results
        formatted = []
        for r in results:
            formatted.append({
                'id': r['id'],
                'score': r.get('_distance', 0),
                'document': r.get('document'),
                'metadata': {k: v for k, v in r.items() if k not in ['id', 'vector', 'document', '_distance']}
            })
        
        return formatted
    
    async def delete(self, ids: List[str]) -> None:
        """Delete vectors."""
        if self.table:
            self.table.delete(f"id IN {tuple(ids)}")
    
    async def update(
        self,
        ids: List[str],
        embeddings: Optional[Union[List[List[float]], np.ndarray]] = None,
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Update vectors (delete and re-add)."""
        await self.delete(ids)
        await self.add(ids, embeddings, documents, metadatas)
    
    async def count(self) -> int:
        """Get count."""
        if not self.table:
            return 0
        return len(self.table)
    
    async def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get by IDs."""
        if not self.table:
            return []
        
        # Search by ID filter
        results = self.table.search().where(f"id IN {tuple(ids)}").to_list()
        
        formatted = []
        for r in results:
            formatted.append({
                'id': r['id'],
                'document': r.get('document'),
                'embedding': r.get('vector'),
                'metadata': {k: v for k, v in r.items() if k not in ['id', 'vector', 'document']}
            })
        
        return formatted


# Factory function
def create_vector_store(config: Dict[str, Any]) -> VectorStore:
    """
    Create vector store based on configuration.
    
    Args:
        config: Vector store configuration
        
    Returns:
        VectorStore instance
    """
    backend = config.get('backend', 'chroma')
    
    if backend == 'chroma':
        return ChromaVectorStore(config)
    elif backend == 'lancedb':
        return LanceDBVectorStore(config)
    elif backend == 'milvus':
        raise NotImplementedError("Milvus support coming soon")
    else:
        raise ValueError(f"Unsupported vector store backend: {backend}")


# Global vector store instance
_global_vector_store: Optional[VectorStore] = None


async def get_global_vector_store(config: Dict[str, Any] = None) -> VectorStore:
    """
    Get or create global vector store (singleton).
    
    Args:
        config: Vector store configuration
        
    Returns:
        Global vector store instance
    """
    global _global_vector_store
    
    if _global_vector_store is None:
        if config is None:
            from config import get_global_config
            config = get_global_config().vector_store.model_dump()
        
        _global_vector_store = create_vector_store(config)
        await _global_vector_store.connect()
    
    return _global_vector_store
