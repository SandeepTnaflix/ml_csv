"""
RAG Pipeline
============

Complete RAG pipeline combining retrieval and generation.

Features:
- End-to-end query processing
- Configurable components
- Caching support
- Logging and metrics

Usage:
    from rag import RAGPipeline
    
    pipeline = RAGPipeline(config)
    await pipeline.initialize()
    
    result = await pipeline.query("What are the view patterns for video 123?")
"""

import logging
from typing import Any, Dict, List, Optional, AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime

from rag.vectorstore.base import BaseVectorStore
from rag.retriever import Retriever
from rag.generator import RAGGenerator, GenerationResult
from models.base import BaseLLM, BaseEmbedding
from core.config import Config, RAGConfig, get_config
from core.registry import get_registry

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    """Complete result from RAG pipeline."""
    query: str
    response: str
    sources: List[Dict[str, Any]]
    context: str
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """
    Complete RAG pipeline for query answering.
    
    Orchestrates:
    1. Query understanding
    2. Document retrieval
    3. Context formatting
    4. Response generation
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        llm: Optional[BaseLLM] = None,
        embedding: Optional[BaseEmbedding] = None,
        vector_store: Optional[BaseVectorStore] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            config: Configuration (uses global if not provided)
            llm: LLM instance (created from config if not provided)
            embedding: Embedding model (created from config if not provided)
            vector_store: Vector store (created from config if not provided)
        """
        self.config = config or get_config()
        self._llm = llm
        self._embedding = embedding
        self._vector_store = vector_store
        self._retriever: Optional[Retriever] = None
        self._generator: Optional[RAGGenerator] = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize all pipeline components."""
        if self._initialized:
            return
        
        registry = get_registry()
        
        # Initialize LLM
        if self._llm is None:
            llm_config = self.config.model.llm
            self._llm = registry.create_llm(llm_config.provider, llm_config)
        await self._llm.load()
        
        # Initialize embedding
        if self._embedding is None:
            emb_config = self.config.model.embedding
            self._embedding = registry.create_embedding(emb_config.provider, emb_config)
        await self._embedding.load()
        
        # Initialize vector store
        if self._vector_store is None:
            vs_config = self.config.vector_store
            if vs_config.provider == "chroma":
                self._vector_store = registry.create_vector_store("chroma", vs_config.chroma)
            elif vs_config.provider == "lancedb":
                self._vector_store = registry.create_vector_store("lancedb", vs_config.lancedb)
        await self._vector_store.initialize()
        
        # Create retriever and generator
        self._retriever = Retriever(
            vector_store=self._vector_store,
            embedding_model=self._embedding,
            config=self.config.rag.retriever
        )
        
        self._generator = RAGGenerator(
            llm=self._llm,
            config=self.config.rag.generator
        )
        
        self._initialized = True
        logger.info("RAG pipeline initialized")
    
    async def close(self) -> None:
        """Close all pipeline components."""
        if self._llm:
            await self._llm.unload()
        if self._embedding:
            await self._embedding.unload()
        if self._vector_store:
            await self._vector_store.close()
        
        self._initialized = False
        logger.info("RAG pipeline closed")
    
    async def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> RAGResult:
        """
        Process a query through the RAG pipeline.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            filter: Metadata filter for retrieval
            **kwargs: Additional generation parameters
            
        Returns:
            RAGResult with response and metadata
        """
        if not self._initialized:
            await self.initialize()
        
        start_time = datetime.now()
        
        # Retrieve relevant documents
        retrieval_start = datetime.now()
        context, sources = await self._retriever.retrieve_with_sources(
            query,
            top_k=top_k,
            filter=filter
        )
        retrieval_time = (datetime.now() - retrieval_start).total_seconds() * 1000
        
        # Generate response
        generation_start = datetime.now()
        result = await self._generator.generate(
            query=query,
            context=context,
            sources=sources,
            **kwargs
        )
        generation_time = (datetime.now() - generation_start).total_seconds() * 1000
        
        total_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return RAGResult(
            query=query,
            response=result.response,
            sources=sources,
            context=context,
            retrieval_time_ms=retrieval_time,
            generation_time_ms=generation_time,
            total_time_ms=total_time,
            metadata={
                **result.metadata,
                "num_sources": len(sources)
            }
        )
    
    async def query_stream(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream a query response.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            filter: Metadata filter
            **kwargs: Additional parameters
            
        Yields:
            Response tokens
        """
        if not self._initialized:
            await self.initialize()
        
        # Retrieve context
        context, _ = await self._retriever.retrieve_with_sources(
            query,
            top_k=top_k,
            filter=filter
        )
        
        # Stream response
        async for token in self._generator.stream_generate(query, context, **kwargs):
            yield token
    
    async def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            texts: Document texts
            metadatas: Optional metadata for each document
            ids: Optional document IDs
            
        Returns:
            List of document IDs
        """
        if not self._initialized:
            await self.initialize()
        
        # Generate embeddings
        embeddings = await self._embedding.embed_documents(texts)
        
        # Create documents
        from rag.vectorstore.base import Document
        documents = []
        for i, text in enumerate(texts):
            doc = Document.create(
                content=text,
                metadata=metadatas[i] if metadatas else {},
                id=ids[i] if ids else None
            )
            doc.embedding = embeddings[i]
            documents.append(doc)
        
        # Add to vector store
        return await self._vector_store.add_documents(documents, embeddings)
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
