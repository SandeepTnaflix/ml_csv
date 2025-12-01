"""
RAG Manager orchestrates embedding generation, vector storage, and retrieval.
"""

from typing import Any, Dict, List, Optional
from config import get_config
from models.base import ModelInterface
from models.model_factory import create_model
from .chunker import TextChunker
from .vector_store import VectorStoreInterface, ChromaVectorStore


class RAGManager:
    """
    Manages RAG pipeline: chunking, embedding, indexing, and retrieval.
    """
    
    def __init__(
        self,
        model: Optional[ModelInterface] = None,
        vector_store: Optional[VectorStoreInterface] = None,
        chunker: Optional[TextChunker] = None
    ):
        """
        Initialize RAG manager.
        
        Args:
            model: Model interface for embeddings
            vector_store: Vector store implementation
            chunker: Text chunker
        """
        config = get_config()
        
        self.model = model or create_model()
        self.vector_store = vector_store or ChromaVectorStore()
        self.chunker = chunker or TextChunker()
        self.config = config.rag
    
    async def index_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: Optional[int] = None
    ) -> List[str]:
        """
        Index documents into the vector store.
        
        Args:
            documents: List of documents with 'text' or 'content' field
            batch_size: Batch size for processing (uses config default if None)
            
        Returns:
            List of document IDs
        """
        batch_size = batch_size or self.config.batch_index_size
        
        # Chunk documents
        chunked_docs = self.chunker.chunk_documents(documents)
        
        # Process in batches
        all_ids = []
        for i in range(0, len(chunked_docs), batch_size):
            batch = chunked_docs[i:i + batch_size]
            
            # Extract texts
            texts = [doc['text'] for doc in batch]
            
            # Generate embeddings
            embeddings = await self.model.embed(texts)
            if isinstance(embeddings[0], float):
                embeddings = [embeddings]
            
            # Prepare metadata
            metadatas = [
                {
                    'document_id': doc['document_id'],
                    'chunk_index': doc['chunk_index'],
                    **doc.get('metadata', {})
                }
                for doc in batch
            ]
            
            # Generate IDs
            ids = [
                f"{doc['document_id']}_chunk_{doc['chunk_index']}"
                for doc in batch
            ]
            
            # Add to vector store
            batch_ids = await self.vector_store.add_documents(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            
            all_ids.extend(batch_ids)
        
        return all_ids
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            top_k: Number of results (uses config default if None)
            filter: Optional metadata filter
            
        Returns:
            List of relevant documents with similarity scores
        """
        top_k = top_k or self.config.top_k
        
        # Generate query embedding
        query_embedding = await self.model.embed(query)
        if isinstance(query_embedding[0], float):
            query_embedding = query_embedding
        
        # Search vector store
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter=filter
        )
        
        # Filter by similarity threshold
        threshold = self.config.similarity_threshold
        filtered_results = [
            r for r in results
            if r.get('distance') is None or (1 - r['distance']) >= threshold
        ]
        
        return filtered_results
    
    async def retrieve_context(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> str:
        """
        Retrieve and format context for RAG.
        
        Args:
            query: Query text
            top_k: Number of results
            
        Returns:
            Formatted context string
        """
        results = await self.retrieve(query, top_k=top_k)
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Context {i}]\n{result['text']}\n"
            )
        
        return "\n".join(context_parts)
