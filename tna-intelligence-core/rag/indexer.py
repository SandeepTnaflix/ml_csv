"""
Indexer for RAG pipeline.

Handles document chunking, embedding generation, and batch indexing
into vector store.
"""

import asyncio
from typing import List, Dict, Any, Optional, AsyncIterator
from dataclasses import dataclass
import hashlib

from .embeddings import EmbeddingModel
from .vector_store import VectorStore


@dataclass
class Document:
    """Document to be indexed."""
    id: str
    content: str
    metadata: Dict[str, Any]


class TextChunker:
    """
    Text chunking strategies for RAG.
    
    Supports:
    - Fixed-size chunking with overlap
    - Sentence-based chunking
    - Paragraph-based chunking
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "fixed"
    ):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            strategy: Chunking strategy (fixed, sentence, paragraph)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
    
    def chunk(self, text: str) -> List[str]:
        """
        Split text into chunks.
        
        Args:
            text: Input text
            
        Returns:
            List of text chunks
        """
        if self.strategy == "fixed":
            return self._chunk_fixed(text)
        elif self.strategy == "sentence":
            return self._chunk_sentences(text)
        elif self.strategy == "paragraph":
            return self._chunk_paragraphs(text)
        else:
            return self._chunk_fixed(text)
    
    def _chunk_fixed(self, text: str) -> List[str]:
        """Fixed-size chunking with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            
            if chunk:
                chunks.append(chunk)
            
            start += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def _chunk_sentences(self, text: str) -> List[str]:
        """Sentence-based chunking."""
        # Simple sentence splitting (in production, use NLTK or spaCy)
        sentences = text.replace('!', '.').replace('?', '.').split('.')
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            if current_size + sentence_size > self.chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Keep last sentence for overlap
                current_chunk = current_chunk[-1:] if self.chunk_overlap > 0 else []
                current_size = len(current_chunk[0]) if current_chunk else 0
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _chunk_paragraphs(self, text: str) -> List[str]:
        """Paragraph-based chunking."""
        paragraphs = text.split('\n\n')
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for para in paragraphs:
            para_size = len(para)
            
            if current_size + para_size > self.chunk_size and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = []
                current_size = 0
            
            current_chunk.append(para)
            current_size += para_size
        
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        return chunks


class Indexer:
    """
    Batch indexer for RAG pipeline.
    
    Features:
    - Document chunking
    - Batch embedding generation
    - Parallel indexing
    - Progress tracking
    - Checkpointing
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        config: Dict[str, Any]
    ):
        """
        Initialize indexer.
        
        Args:
            embedding_model: Embedding model
            vector_store: Vector store
            config: RAG configuration
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.config = config
        
        self.chunker = TextChunker(
            chunk_size=config.get('chunk_size', 512),
            chunk_overlap=config.get('chunk_overlap', 50),
            strategy=config.get('chunk_strategy', 'fixed')
        )
    
    async def index_document(
        self,
        document: Document,
        chunk_metadata: bool = True
    ) -> int:
        """
        Index a single document.
        
        Args:
            document: Document to index
            chunk_metadata: Whether to add chunk info to metadata
            
        Returns:
            Number of chunks indexed
        """
        # Chunk document
        chunks = self.chunker.chunk(document.content)
        
        # Generate chunk IDs and metadata
        chunk_ids = []
        chunk_metadatas = []
        
        for i, chunk in enumerate(chunks):
            # Generate unique chunk ID
            chunk_id = f"{document.id}_chunk_{i}"
            chunk_ids.append(chunk_id)
            
            # Prepare metadata
            metadata = document.metadata.copy()
            if chunk_metadata:
                metadata.update({
                    'doc_id': document.id,
                    'chunk_index': i,
                    'total_chunks': len(chunks)
                })
            chunk_metadatas.append(metadata)
        
        # Generate embeddings
        embeddings = await self.embedding_model.embed_batch(chunks)
        
        # Add to vector store
        await self.vector_store.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=chunk_metadatas
        )
        
        return len(chunks)
    
    async def index_documents(
        self,
        documents: List[Document],
        batch_size: int = 100,
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Index multiple documents in batches.
        
        Args:
            documents: List of documents to index
            batch_size: Batch size for processing
            show_progress: Show progress information
            
        Returns:
            Indexing statistics
        """
        total_docs = len(documents)
        total_chunks = 0
        processed_docs = 0
        
        # Process in batches
        for i in range(0, total_docs, batch_size):
            batch = documents[i:i + batch_size]
            
            # Index batch
            for doc in batch:
                chunks = await self.index_document(doc)
                total_chunks += chunks
                processed_docs += 1
            
            if show_progress:
                print(f"Indexed {processed_docs}/{total_docs} documents ({total_chunks} chunks)")
        
        return {
            'total_documents': total_docs,
            'processed_documents': processed_docs,
            'total_chunks': total_chunks,
            'avg_chunks_per_doc': total_chunks / total_docs if total_docs > 0 else 0
        }
    
    async def update_document(
        self,
        document: Document
    ) -> int:
        """
        Update an existing document (delete old chunks, index new).
        
        Args:
            document: Updated document
            
        Returns:
            Number of new chunks
        """
        # Find and delete old chunks
        old_chunk_ids = await self._find_document_chunks(document.id)
        if old_chunk_ids:
            await self.vector_store.delete(old_chunk_ids)
        
        # Index new version
        return await self.index_document(document)
    
    async def delete_document(
        self,
        document_id: str
    ) -> int:
        """
        Delete document and all its chunks.
        
        Args:
            document_id: Document ID
            
        Returns:
            Number of chunks deleted
        """
        chunk_ids = await self._find_document_chunks(document_id)
        if chunk_ids:
            await self.vector_store.delete(chunk_ids)
        return len(chunk_ids)
    
    async def _find_document_chunks(
        self,
        document_id: str
    ) -> List[str]:
        """
        Find all chunk IDs for a document.
        
        Args:
            document_id: Document ID
            
        Returns:
            List of chunk IDs
        """
        # This is a simplified implementation
        # In production, query vector store by metadata filter
        # For now, use naming convention
        return [f"{document_id}_chunk_{i}" for i in range(1000)]  # Placeholder
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get indexing statistics.
        
        Returns:
            Statistics dictionary
        """
        total_vectors = await self.vector_store.count()
        
        return {
            'total_vectors': total_vectors,
            'embedding_dim': self.embedding_model.get_embedding_dim(),
            'chunk_size': self.chunker.chunk_size,
            'chunk_overlap': self.chunker.chunk_overlap
        }


def generate_doc_id(content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """
    Generate unique document ID from content and metadata.
    
    Args:
        content: Document content
        metadata: Optional metadata
        
    Returns:
        Unique document ID (hash)
    """
    data = content
    if metadata:
        data += str(sorted(metadata.items()))
    
    return hashlib.sha256(data.encode()).hexdigest()[:16]


async def create_indexer(
    embedding_model: EmbeddingModel,
    vector_store: VectorStore,
    config: Dict[str, Any]
) -> Indexer:
    """
    Create an indexer instance.
    
    Args:
        embedding_model: Embedding model
        vector_store: Vector store
        config: RAG configuration
        
    Returns:
        Indexer instance
    """
    return Indexer(embedding_model, vector_store, config)
