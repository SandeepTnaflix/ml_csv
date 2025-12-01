"""
ChromaDB Vector Store
=====================

Vector store implementation using ChromaDB.

Features:
- Persistent storage
- Metadata filtering
- Fast similarity search

Usage:
    from rag.vectorstore import ChromaVectorStore
    from core.config import get_config
    
    config = get_config()
    store = ChromaVectorStore(config.vector_store.chroma)
    
    async with store:
        await store.add_documents(documents)
        results = await store.search(query_embedding)
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

from rag.vectorstore.base import BaseVectorStore, Document, SearchResult
from core.config import ChromaConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """
    ChromaDB-based vector store.
    
    Provides persistent, fast vector similarity search.
    """
    
    def __init__(self, config: ChromaConfig):
        """
        Initialize the ChromaDB vector store.
        
        Args:
            config: ChromaDB configuration
        """
        super().__init__(config)
        self._client = None
        self._collection = None
    
    async def initialize(self) -> None:
        """Initialize ChromaDB client and collection."""
        if self._initialized:
            return
        
        try:
            import chromadb
            from chromadb.config import Settings
            
            logger.info(f"Initializing ChromaDB at {self.config.persist_directory}")
            
            # Create persist directory
            persist_dir = Path(self.config.persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)
            
            loop = asyncio.get_event_loop()
            
            def init():
                # Initialize client with persistence
                client = chromadb.PersistentClient(
                    path=str(persist_dir),
                    settings=Settings(
                        anonymized_telemetry=False,
                        allow_reset=True
                    )
                )
                
                # Get or create collection
                collection = client.get_or_create_collection(
                    name=self.config.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                
                return client, collection
            
            self._client, self._collection = await loop.run_in_executor(None, init)
            self._initialized = True
            
            logger.info(
                f"ChromaDB initialized: {self.config.collection_name} "
                f"({await self.count()} documents)"
            )
            
        except ImportError:
            raise ImportError("chromadb package not installed")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    async def close(self) -> None:
        """Close the ChromaDB connection."""
        # ChromaDB PersistentClient handles cleanup automatically
        self._client = None
        self._collection = None
        self._initialized = False
        logger.info("ChromaDB closed")
    
    async def add_documents(
        self,
        documents: List[Document],
        embeddings: Optional[List[List[float]]] = None
    ) -> List[str]:
        """
        Add documents to ChromaDB.
        
        Args:
            documents: List of documents to add
            embeddings: Pre-computed embeddings
            
        Returns:
            List of document IDs
        """
        if not self._initialized:
            await self.initialize()
        
        if not documents:
            return []
        
        ids = [doc.id for doc in documents]
        contents = [doc.content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Use provided embeddings or document embeddings
        if embeddings is None:
            embeddings = [doc.embedding for doc in documents if doc.embedding]
            if len(embeddings) != len(documents):
                embeddings = None  # Let Chroma compute embeddings
        
        loop = asyncio.get_event_loop()
        
        def add():
            kwargs = {
                "ids": ids,
                "documents": contents,
                "metadatas": metadatas
            }
            if embeddings:
                kwargs["embeddings"] = embeddings
            
            self._collection.add(**kwargs)
        
        await loop.run_in_executor(None, add)
        
        logger.debug(f"Added {len(documents)} documents to ChromaDB")
        return ids
    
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
            top_k: Number of results
            filter: Metadata filter
            
        Returns:
            List of SearchResult
        """
        if not self._initialized:
            await self.initialize()
        
        loop = asyncio.get_event_loop()
        
        def query():
            kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"]
            }
            if filter:
                kwargs["where"] = filter
            
            return self._collection.query(**kwargs)
        
        results = await loop.run_in_executor(None, query)
        
        # Convert to SearchResult
        search_results = []
        
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                doc = Document(
                    id=doc_id,
                    content=results["documents"][0][i] if results["documents"] else "",
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {}
                )
                
                # Convert distance to similarity score (Chroma uses L2/cosine distance)
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # Convert distance to similarity
                
                search_results.append(SearchResult(document=doc, score=score))
        
        return search_results
    
    async def delete(
        self,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Delete documents from ChromaDB.
        
        Args:
            ids: Document IDs to delete
            filter: Metadata filter
            
        Returns:
            Number of deleted documents
        """
        if not self._initialized:
            await self.initialize()
        
        loop = asyncio.get_event_loop()
        
        if ids is None and filter is None:
            # Delete all - reset collection
            count = await self.count()
            
            def reset():
                self._client.delete_collection(self.config.collection_name)
                return self._client.create_collection(
                    name=self.config.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
            
            self._collection = await loop.run_in_executor(None, reset)
            return count
        
        def delete():
            kwargs = {}
            if ids:
                kwargs["ids"] = ids
            if filter:
                kwargs["where"] = filter
            
            self._collection.delete(**kwargs)
            return len(ids) if ids else 0
        
        deleted = await loop.run_in_executor(None, delete)
        return deleted
    
    async def get(
        self,
        ids: List[str]
    ) -> List[Optional[Document]]:
        """
        Get documents by ID.
        
        Args:
            ids: Document IDs
            
        Returns:
            List of documents
        """
        if not self._initialized:
            await self.initialize()
        
        loop = asyncio.get_event_loop()
        
        def fetch():
            return self._collection.get(
                ids=ids,
                include=["documents", "metadatas"]
            )
        
        results = await loop.run_in_executor(None, fetch)
        
        # Build ID to result mapping
        id_to_idx = {id_: i for i, id_ in enumerate(results["ids"])}
        
        documents = []
        for id_ in ids:
            if id_ in id_to_idx:
                idx = id_to_idx[id_]
                doc = Document(
                    id=id_,
                    content=results["documents"][idx] if results["documents"] else "",
                    metadata=results["metadatas"][idx] if results["metadatas"] else {}
                )
                documents.append(doc)
            else:
                documents.append(None)
        
        return documents
    
    async def count(self) -> int:
        """
        Get document count.
        
        Returns:
            Number of documents
        """
        if not self._initialized:
            await self.initialize()
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._collection.count)
    
    async def update_documents(
        self,
        documents: List[Document],
        embeddings: Optional[List[List[float]]] = None
    ) -> None:
        """
        Update existing documents.
        
        Args:
            documents: Documents with updated content/metadata
            embeddings: Updated embeddings
        """
        if not self._initialized:
            await self.initialize()
        
        loop = asyncio.get_event_loop()
        
        def update():
            kwargs = {
                "ids": [doc.id for doc in documents],
                "documents": [doc.content for doc in documents],
                "metadatas": [doc.metadata for doc in documents]
            }
            if embeddings:
                kwargs["embeddings"] = embeddings
            
            self._collection.update(**kwargs)
        
        await loop.run_in_executor(None, update)


# Register with the component registry
def _register():
    """Register the Chroma vector store."""
    registry = get_registry()
    registry.register_vector_store("chroma", ChromaVectorStore)

_register()
