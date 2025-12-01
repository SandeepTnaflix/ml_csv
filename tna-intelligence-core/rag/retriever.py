"""
Document Retriever
==================

Retrieves relevant documents from vector store for RAG.

Features:
- Multi-source retrieval
- Reranking
- Metadata filtering
- Hybrid search support

Usage:
    from rag import Retriever
    
    retriever = Retriever(vector_store, embedding_model)
    results = await retriever.retrieve("What are the view patterns?")
"""

import logging
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass

from rag.vectorstore.base import BaseVectorStore, SearchResult
from models.base import BaseEmbedding
from core.config import RetrieverConfig

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result from document retrieval."""
    query: str
    results: List[SearchResult]
    context: str
    metadata: Dict[str, Any]


class Retriever:
    """
    Document retriever for RAG pipeline.
    
    Handles:
    - Query embedding
    - Vector similarity search
    - Result reranking
    - Context formatting
    """
    
    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_model: BaseEmbedding,
        config: Optional[RetrieverConfig] = None
    ):
        """
        Initialize the retriever.
        
        Args:
            vector_store: Vector store for document storage
            embedding_model: Model for query embedding
            config: Retriever configuration
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.config = config or RetrieverConfig()
        self._reranker = None
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None
    ) -> RetrievalResult:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query string
            top_k: Number of results (overrides config)
            filter: Metadata filter
            min_score: Minimum similarity score
            
        Returns:
            RetrievalResult with documents and context
        """
        top_k = top_k or self.config.top_k
        min_score = min_score or self.config.similarity_threshold
        
        # Embed query
        query_embedding = await self.embedding_model.embed_query(query)
        
        # Search vector store
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k * 2 if self.config.rerank else top_k,  # Get more for reranking
            filter=filter
        )
        
        # Filter by minimum score
        results = [r for r in results if r.score >= min_score]
        
        # Rerank if enabled
        if self.config.rerank and len(results) > top_k:
            results = await self._rerank(query, results, top_k)
        else:
            results = results[:top_k]
        
        # Format context
        context = self._format_context(results)
        
        return RetrievalResult(
            query=query,
            results=results,
            context=context,
            metadata={
                "top_k": top_k,
                "num_results": len(results),
                "filter": filter
            }
        )
    
    async def retrieve_with_sources(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        Retrieve documents and return context with sources.
        
        Args:
            query: Query string
            top_k: Number of results
            filter: Metadata filter
            
        Returns:
            Tuple of (context_string, source_list)
        """
        result = await self.retrieve(query, top_k=top_k, filter=filter)
        
        sources = []
        for i, r in enumerate(result.results):
            sources.append({
                "index": i + 1,
                "content": r.content[:200] + "..." if len(r.content) > 200 else r.content,
                "score": r.score,
                "metadata": r.metadata
            })
        
        return result.context, sources
    
    async def _rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: int
    ) -> List[SearchResult]:
        """
        Rerank results using cross-encoder or other reranking method.
        
        Args:
            query: Original query
            results: Initial search results
            top_k: Final number of results
            
        Returns:
            Reranked results
        """
        # TODO: Implement cross-encoder reranking
        # For now, just return top-k by score
        return sorted(results, key=lambda x: x.score, reverse=True)[:top_k]
    
    def _format_context(
        self,
        results: List[SearchResult],
        max_length: int = 4096
    ) -> str:
        """
        Format search results into a context string for LLM.
        
        Args:
            results: Search results
            max_length: Maximum context length
            
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results):
            # Format each result
            part = f"[Document {i+1}]\n{result.content}\n"
            
            # Check length
            if current_length + len(part) > max_length:
                # Truncate if needed
                remaining = max_length - current_length - 50
                if remaining > 100:
                    part = f"[Document {i+1}]\n{result.content[:remaining]}...\n"
                    context_parts.append(part)
                break
            
            context_parts.append(part)
            current_length += len(part)
        
        return "\n".join(context_parts)
    
    async def batch_retrieve(
        self,
        queries: List[str],
        top_k: Optional[int] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve for multiple queries.
        
        Args:
            queries: List of query strings
            top_k: Results per query
            
        Returns:
            List of RetrievalResult
        """
        results = []
        for query in queries:
            result = await self.retrieve(query, top_k=top_k)
            results.append(result)
        return results


class HybridRetriever(Retriever):
    """
    Hybrid retriever combining vector search with keyword search.
    
    Useful for combining semantic similarity with exact matching.
    """
    
    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_model: BaseEmbedding,
        keyword_search_fn: Optional[Callable] = None,
        config: Optional[RetrieverConfig] = None,
        alpha: float = 0.5
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: Vector store
            embedding_model: Embedding model
            keyword_search_fn: Function for keyword search
            config: Retriever config
            alpha: Weight for vector search (1-alpha for keyword)
        """
        super().__init__(vector_store, embedding_model, config)
        self.keyword_search_fn = keyword_search_fn
        self.alpha = alpha
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None
    ) -> RetrievalResult:
        """
        Retrieve using hybrid search.
        
        Combines vector similarity and keyword matching.
        """
        top_k = top_k or self.config.top_k
        
        # Vector search
        vector_results = await super().retrieve(
            query, 
            top_k=top_k * 2,
            filter=filter,
            min_score=0.0  # We'll handle scoring ourselves
        )
        
        # Keyword search (if available)
        if self.keyword_search_fn:
            keyword_results = await self.keyword_search_fn(query, top_k=top_k * 2)
        else:
            keyword_results = []
        
        # Combine results
        combined = self._combine_results(
            vector_results.results,
            keyword_results,
            top_k
        )
        
        min_score = min_score or self.config.similarity_threshold
        combined = [r for r in combined if r.score >= min_score]
        
        context = self._format_context(combined)
        
        return RetrievalResult(
            query=query,
            results=combined,
            context=context,
            metadata={
                "top_k": top_k,
                "num_results": len(combined),
                "hybrid": True,
                "alpha": self.alpha
            }
        )
    
    def _combine_results(
        self,
        vector_results: List[SearchResult],
        keyword_results: List[Any],
        top_k: int
    ) -> List[SearchResult]:
        """
        Combine vector and keyword results using reciprocal rank fusion.
        """
        # RRF combination
        doc_scores = {}
        k = 60  # RRF constant
        
        # Add vector results
        for rank, result in enumerate(vector_results):
            doc_id = result.document.id
            score = 1 / (k + rank + 1) * self.alpha
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score
        
        # Add keyword results
        for rank, result in enumerate(keyword_results):
            doc_id = result.get("id") or str(rank)
            score = 1 / (k + rank + 1) * (1 - self.alpha)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score
        
        # Sort by combined score
        sorted_ids = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Build result list
        vector_map = {r.document.id: r for r in vector_results}
        
        combined = []
        for doc_id, score in sorted_ids[:top_k]:
            if doc_id in vector_map:
                result = vector_map[doc_id]
                combined.append(SearchResult(
                    document=result.document,
                    score=score
                ))
        
        return combined
