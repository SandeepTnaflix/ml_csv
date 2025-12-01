"""
RAG pipeline orchestration for retrieval-augmented generation.
"""

from typing import List, Dict, Any, Optional
import logging

from ..rag import BaseEmbeddingEngine, BaseVectorStore
from ..models import Message, MessageRole

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    RAG pipeline for retrieval-augmented generation.
    
    Combines:
    - Vector search for relevant context
    - LLM generation with retrieved context
    """
    
    def __init__(
        self,
        embedding_engine: BaseEmbeddingEngine,
        vector_store: BaseVectorStore,
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            embedding_engine: Embedding engine instance
            vector_store: Vector store instance
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
    
    async def retrieve(
        self,
        query: str,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query string
            filter: Optional metadata filter
            
        Returns:
            List of relevant documents with metadata
        """
        # Generate query embedding
        query_embedding = await self.embedding_engine.embed(query)
        
        # Search vector store
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.top_k,
            filter=filter
        )
        
        # Filter by similarity threshold
        filtered_results = [
            r for r in results if r.score >= self.similarity_threshold
        ]
        
        return [
            {
                "content": r.content,
                "metadata": r.metadata,
                "score": r.score
            }
            for r in filtered_results
        ]
    
    async def augment_prompt(
        self,
        query: str,
        base_messages: List[Message],
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Message]:
        """
        Augment prompt with retrieved context.
        
        Args:
            query: User query
            base_messages: Base conversation messages
            filter: Optional metadata filter
            
        Returns:
            Augmented message list with retrieved context
        """
        # Retrieve relevant documents
        retrieved_docs = await self.retrieve(query, filter)
        
        if not retrieved_docs:
            return base_messages
        
        # Build context from retrieved documents
        context_parts = ["Retrieved relevant context:"]
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(f"\n[{i}] {doc['content']}")
            if doc['metadata']:
                context_parts.append(f"   Metadata: {doc['metadata']}")
        
        context = "\n".join(context_parts)
        
        # Insert context after system message
        augmented_messages = [base_messages[0]] if base_messages else []
        augmented_messages.append(Message(
            role=MessageRole.USER,
            content=f"{context}\n\nUser query: {query}"
        ))
        
        # Add remaining messages
        if len(base_messages) > 1:
            augmented_messages.extend(base_messages[1:])
        
        return augmented_messages
