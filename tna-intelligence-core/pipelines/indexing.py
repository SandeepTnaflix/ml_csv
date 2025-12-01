"""
Indexing Pipeline
=================

Batch indexing pipeline for embedding and storing documents.

Features:
- Batch embedding generation
- Parallel processing
- Incremental updates
- Progress tracking
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime

from core.config import Config
from models.base import BaseEmbedding
from rag.vectorstore.base import BaseVectorStore, Document

logger = logging.getLogger(__name__)


@dataclass
class IndexingResult:
    """Result of indexing operation."""
    documents_indexed: int
    documents_failed: int
    duration_ms: float
    errors: List[str] = field(default_factory=list)


class IndexingPipeline:
    """
    Batch indexing pipeline.
    
    Handles:
    - Document chunking
    - Batch embedding generation
    - Vector store insertion
    - Error handling
    """
    
    def __init__(
        self,
        embedding: BaseEmbedding,
        vector_store: BaseVectorStore,
        config: Config,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        batch_size: int = 100
    ):
        """
        Initialize indexing pipeline.
        
        Args:
            embedding: Embedding model
            vector_store: Vector store
            config: Configuration
            chunk_size: Characters per chunk
            chunk_overlap: Overlap between chunks
            batch_size: Documents per batch
        """
        self.embedding = embedding
        self.vector_store = vector_store
        self.config = config
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size
    
    async def index_documents(
        self,
        documents: List[Document],
        on_progress: Optional[Callable[[int, int], None]] = None
    ) -> IndexingResult:
        """
        Index a list of documents.
        
        Args:
            documents: Documents to index
            on_progress: Progress callback (current, total)
            
        Returns:
            IndexingResult with statistics
        """
        start_time = datetime.now()
        indexed = 0
        failed = 0
        errors = []
        
        # Process in batches
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i:i + self.batch_size]
            
            try:
                # Generate embeddings
                texts = [doc.content for doc in batch]
                embeddings = await self.embedding.embed_documents(texts)
                
                # Assign embeddings
                for doc, emb in zip(batch, embeddings):
                    doc.embedding = emb
                
                # Store in vector store
                await self.vector_store.add_documents(batch, embeddings)
                
                indexed += len(batch)
                
                if on_progress:
                    on_progress(indexed, len(documents))
                    
            except Exception as e:
                failed += len(batch)
                errors.append(f"Batch {i}: {str(e)}")
                logger.error(f"Indexing batch failed: {e}")
        
        end_time = datetime.now()
        duration_ms = (end_time - start_time).total_seconds() * 1000
        
        return IndexingResult(
            documents_indexed=indexed,
            documents_failed=failed,
            duration_ms=duration_ms,
            errors=errors
        )
    
    async def index_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None
    ) -> IndexingResult:
        """
        Index raw texts.
        
        Args:
            texts: Texts to index
            metadatas: Optional metadata for each text
            on_progress: Progress callback
            
        Returns:
            IndexingResult
        """
        documents = []
        
        for i, text in enumerate(texts):
            # Chunk if needed
            chunks = self._chunk_text(text)
            
            for j, chunk in enumerate(chunks):
                doc = Document.create(
                    content=chunk,
                    metadata={
                        **(metadatas[i] if metadatas else {}),
                        "chunk_index": j,
                        "total_chunks": len(chunks)
                    }
                )
                documents.append(doc)
        
        return await self.index_documents(documents, on_progress)
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        Chunk text into smaller pieces.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence end
                for sep in ['. ', '! ', '? ', '\n\n', '\n']:
                    pos = text.rfind(sep, start, end)
                    if pos > start:
                        end = pos + len(sep)
                        break
            
            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap
        
        return chunks
    
    async def update_document(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Update an existing document.
        
        Args:
            doc_id: Document ID
            content: New content
            metadata: New metadata
            
        Returns:
            True if successful
        """
        try:
            # Generate new embedding
            embedding = await self.embedding.embed_query(content)
            
            doc = Document(
                id=doc_id,
                content=content,
                metadata=metadata or {},
                embedding=embedding
            )
            
            # Delete old and add new
            await self.vector_store.delete(ids=[doc_id])
            await self.vector_store.add_documents([doc], [embedding])
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to update document {doc_id}: {e}")
            return False
    
    async def delete_documents(self, ids: List[str]) -> int:
        """
        Delete documents by ID.
        
        Args:
            ids: Document IDs to delete
            
        Returns:
            Number deleted
        """
        return await self.vector_store.delete(ids=ids)
