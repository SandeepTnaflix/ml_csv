"""
Retriever for RAG pipeline.

Handles semantic search, retrieval, reranking, and context compression.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
from dataclasses import dataclass

from .embeddings import EmbeddingModel
from .vector_store import VectorStore


@dataclass
class RetrievalResult:
    """Single retrieval result."""
    id: str
    content: str
    score: float
    metadata: Dict[str, Any]
    rerank_score: Optional[float] = None


class Retriever:
    """
    Retriever for semantic search and RAG.
    
    Features:
    - Semantic search via embeddings
    - Hybrid search (dense + sparse)
    - Reranking
    - Context compression
    - Metadata filtering
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        config: Dict[str, Any]
    ):
        """
        Initialize retriever.
        
        Args:
            embedding_model: Embedding model for queries
            vector_store: Vector store for search
            config: RAG configuration
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.config = config
        
        self.top_k = config.get('top_k', 5)
        self.score_threshold = config.get('score_threshold', 0.7)
        self.rerank = config.get('rerank', False)
        self.rerank_model_name = config.get('rerank_model')
        
        self.reranker = None
        if self.rerank and self.rerank_model_name:
            self._load_reranker()
    
    def _load_reranker(self):
        """Load reranking model."""
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.rerank_model_name)
        except Exception as e:
            print(f"Failed to load reranker: {e}")
            self.rerank = False
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filter: Metadata filter
            score_threshold: Minimum similarity score
            
        Returns:
            List of retrieval results
        """
        top_k = top_k or self.top_k
        score_threshold = score_threshold or self.score_threshold
        
        # Generate query embedding
        query_embedding = await self.embedding_model.embed(query)
        
        # Search vector store (get more if we're reranking)
        search_k = top_k * 3 if self.rerank else top_k
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=search_k,
            filter=filter
        )
        
        # Filter by score threshold
        results = [r for r in results if r['score'] >= score_threshold]
        
        # Rerank if enabled
        if self.rerank and self.reranker and results:
            results = self._rerank_results(query, results)
            results = results[:top_k]  # Take top_k after reranking
        
        # Convert to RetrievalResult objects
        retrieval_results = []
        for r in results:
            retrieval_results.append(RetrievalResult(
                id=r['id'],
                content=r.get('document', ''),
                score=r['score'],
                metadata=r.get('metadata', {}),
                rerank_score=r.get('rerank_score')
            ))
        
        return retrieval_results
    
    def _rerank_results(
        self,
        query: str,
        results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Rerank results using cross-encoder.
        
        Args:
            query: Original query
            results: Initial retrieval results
            
        Returns:
            Reranked results
        """
        if not self.reranker:
            return results
        
        # Prepare query-document pairs
        pairs = [[query, r.get('document', '')] for r in results]
        
        # Get reranking scores
        rerank_scores = self.reranker.predict(pairs)
        
        # Add rerank scores to results
        for i, score in enumerate(rerank_scores):
            results[i]['rerank_score'] = float(score)
        
        # Sort by rerank score
        results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        return results
    
    async def retrieve_batch(
        self,
        queries: List[str],
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[List[RetrievalResult]]:
        """
        Retrieve for multiple queries in batch.
        
        Args:
            queries: List of queries
            top_k: Number of results per query
            filter: Metadata filter
            
        Returns:
            List of result lists (one per query)
        """
        results = []
        for query in queries:
            query_results = await self.retrieve(query, top_k=top_k, filter=filter)
            results.append(query_results)
        
        return results
    
    async def get_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        max_length: Optional[int] = None
    ) -> str:
        """
        Retrieve and format context for RAG.
        
        Args:
            query: Search query
            top_k: Number of results
            max_length: Maximum context length in characters
            
        Returns:
            Formatted context string
        """
        max_length = max_length or self.config.get('max_context_length', 2048)
        
        results = await self.retrieve(query, top_k=top_k)
        
        # Format context
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            part = f"[{i}] {result.content}"
            
            if current_length + len(part) > max_length:
                # Truncate if needed
                remaining = max_length - current_length
                if remaining > 100:  # Only add if we have reasonable space
                    part = part[:remaining] + "..."
                    context_parts.append(part)
                break
            
            context_parts.append(part)
            current_length += len(part)
        
        return "\n\n".join(context_parts)
    
    async def similarity_search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[tuple[str, float]]:
        """
        Simple similarity search returning (id, score) pairs.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of (id, score) tuples
        """
        results = await self.retrieve(query, top_k=top_k)
        return [(r.id, r.score) for r in results]


async def create_retriever(
    embedding_model: EmbeddingModel,
    vector_store: VectorStore,
    config: Dict[str, Any]
) -> Retriever:
    """
    Create a retriever instance.
    
    Args:
        embedding_model: Embedding model
        vector_store: Vector store
        config: RAG configuration
        
    Returns:
        Retriever instance
    """
    return Retriever(embedding_model, vector_store, config)
