"""
LanceDB Vector Store
====================

Vector store implementation using LanceDB.

Features:
- Columnar storage
- Fast similarity search
- SQL-like filtering
- No external dependencies

Usage:
    from rag.vectorstore import LanceDBVectorStore
    from core.config import get_config
    
    config = get_config()
    store = LanceDBVectorStore(config.vector_store.lancedb)
    
    async with store:
        await store.add_documents(documents)
        results = await store.search(query_embedding)
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

from rag.vectorstore.base import BaseVectorStore, Document, SearchResult
from core.config import LanceDBConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class LanceDBVectorStore(BaseVectorStore):
    """
    LanceDB-based vector store.
    
    Provides fast, file-based vector similarity search.
    """
    
    def __init__(self, config: LanceDBConfig):
        """
        Initialize the LanceDB vector store.
        
        Args:
            config: LanceDB configuration
        """
        super().__init__(config)
        self._db = None
        self._table = None
    
    async def initialize(self) -> None:
        """Initialize LanceDB connection and table."""
        if self._initialized:
            return
        
        try:
            import lancedb
            
            logger.info(f"Initializing LanceDB at {self.config.uri}")
            
            # Create directory if needed
            uri_path = Path(self.config.uri)
            uri_path.mkdir(parents=True, exist_ok=True)
            
            loop = asyncio.get_event_loop()
            
            def init():
                db = lancedb.connect(self.config.uri)
                
                # Check if table exists
                if self.config.table_name in db.table_names():
                    table = db.open_table(self.config.table_name)
                else:
                    table = None
                
                return db, table
            
            self._db, self._table = await loop.run_in_executor(None, init)
            self._initialized = True
            
            count = await self.count() if self._table else 0
            logger.info(
                f"LanceDB initialized: {self.config.table_name} ({count} documents)"
            )
            
        except ImportError:
            raise ImportError("lancedb package not installed")
        except Exception as e:
            logger.error(f"Failed to initialize LanceDB: {e}")
            raise
    
    async def close(self) -> None:
        """Close the LanceDB connection."""
        self._db = None
        self._table = None
        self._initialized = False
        logger.info("LanceDB closed")
    
    async def add_documents(
        self,
        documents: List[Document],
        embeddings: Optional[List[List[float]]] = None
    ) -> List[str]:
        """
        Add documents to LanceDB.
        
        Args:
            documents: List of documents to add
            embeddings: Pre-computed embeddings (required for LanceDB)
            
        Returns:
            List of document IDs
        """
        if not self._initialized:
            await self.initialize()
        
        if not documents:
            return []
        
        if embeddings is None:
            embeddings = [doc.embedding for doc in documents]
            if None in embeddings:
                raise ValueError("Embeddings required for LanceDB")
        
        # Build data for LanceDB
        data = []
        for doc, emb in zip(documents, embeddings):
            record = {
                "id": doc.id,
                "content": doc.content,
                "vector": emb,
                **{f"meta_{k}": v for k, v in doc.metadata.items()}
            }
            data.append(record)
        
        loop = asyncio.get_event_loop()
        
        def add():
            if self._table is None:
                # Create table with first batch
                self._table = self._db.create_table(
                    self.config.table_name,
                    data=data
                )
            else:
                # Add to existing table
                self._table.add(data)
        
        await loop.run_in_executor(None, add)
        
        logger.debug(f"Added {len(documents)} documents to LanceDB")
        return [doc.id for doc in documents]
    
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
            filter: Metadata filter (SQL WHERE clause)
            
        Returns:
            List of SearchResult
        """
        if not self._initialized:
            await self.initialize()
        
        if self._table is None:
            return []
        
        loop = asyncio.get_event_loop()
        
        def query():
            search = self._table.search(query_embedding)
            
            if filter:
                # Convert filter dict to SQL WHERE clause
                where_clauses = []
                for key, value in filter.items():
                    if isinstance(value, str):
                        where_clauses.append(f"meta_{key} = '{value}'")
                    else:
                        where_clauses.append(f"meta_{key} = {value}")
                
                if where_clauses:
                    search = search.where(" AND ".join(where_clauses))
            
            return search.limit(top_k).to_list()
        
        results = await loop.run_in_executor(None, query)
        
        # Convert to SearchResult
        search_results = []
        for row in results:
            # Extract metadata (columns starting with meta_)
            metadata = {
                k[5:]: v for k, v in row.items()
                if k.startswith("meta_")
            }
            
            doc = Document(
                id=row["id"],
                content=row["content"],
                metadata=metadata
            )
            
            # LanceDB returns _distance (lower is better)
            score = 1 - row.get("_distance", 0)
            
            search_results.append(SearchResult(document=doc, score=score))
        
        return search_results
    
    async def delete(
        self,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Delete documents from LanceDB.
        
        Args:
            ids: Document IDs to delete
            filter: Metadata filter
            
        Returns:
            Number of deleted documents
        """
        if not self._initialized:
            await self.initialize()
        
        if self._table is None:
            return 0
        
        loop = asyncio.get_event_loop()
        
        if ids is None and filter is None:
            # Delete all - drop and recreate table
            count = await self.count()
            
            def drop():
                self._db.drop_table(self.config.table_name)
                return count
            
            deleted = await loop.run_in_executor(None, drop)
            self._table = None
            return deleted
        
        # Build WHERE clause
        where_clauses = []
        if ids:
            id_list = ", ".join(f"'{id_}'" for id_ in ids)
            where_clauses.append(f"id IN ({id_list})")
        
        if filter:
            for key, value in filter.items():
                if isinstance(value, str):
                    where_clauses.append(f"meta_{key} = '{value}'")
                else:
                    where_clauses.append(f"meta_{key} = {value}")
        
        def delete():
            where = " AND ".join(where_clauses)
            self._table.delete(where)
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
        
        if self._table is None:
            return [None] * len(ids)
        
        loop = asyncio.get_event_loop()
        
        def fetch():
            id_list = ", ".join(f"'{id_}'" for id_ in ids)
            return self._table.search().where(f"id IN ({id_list})").to_list()
        
        results = await loop.run_in_executor(None, fetch)
        
        # Build ID to result mapping
        id_to_row = {row["id"]: row for row in results}
        
        documents = []
        for id_ in ids:
            if id_ in id_to_row:
                row = id_to_row[id_]
                metadata = {
                    k[5:]: v for k, v in row.items()
                    if k.startswith("meta_")
                }
                doc = Document(
                    id=id_,
                    content=row["content"],
                    metadata=metadata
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
        
        if self._table is None:
            return 0
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: len(self._table))


# Register with the component registry
def _register():
    """Register the LanceDB vector store."""
    registry = get_registry()
    registry.register_vector_store("lancedb", LanceDBVectorStore)

_register()
