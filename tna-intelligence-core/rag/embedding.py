"""
Embedding engine abstraction for RAG pipeline.
Supports multiple embedding providers (sentence-transformers, OpenAI, etc.)
"""

from abc import ABC, abstractmethod
from typing import List, Union
import numpy as np


class BaseEmbeddingEngine(ABC):
    """
    Base interface for embedding engines.
    
    All embedding engines must implement:
    - Text to vector conversion
    - Batch processing
    - Dimension information
    """
    
    @abstractmethod
    async def embed(self, text: str) -> np.ndarray:
        """
        Embed a single text string.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as numpy array
        """
        pass
    
    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Embed multiple texts in batch.
        
        Args:
            texts: List of input texts
            
        Returns:
            Array of embedding vectors (shape: [len(texts), embedding_dim])
        """
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Get embedding dimension."""
        pass


class SentenceTransformerEmbedding(BaseEmbeddingEngine):
    """
    Sentence Transformers embedding engine.
    
    Uses sentence-transformers library for efficient embeddings.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        """
        Initialize sentence transformer embedding engine.
        
        Args:
            model_name: Model identifier
            device: Device to run on (cpu/cuda)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        self._dimension = None
    
    async def load(self):
        """Load the embedding model."""
        import asyncio
        from sentence_transformers import SentenceTransformer
        
        loop = asyncio.get_event_loop()
        self.model = await loop.run_in_executor(
            None,
            lambda: SentenceTransformer(self.model_name, device=self.device)
        )
        # Get dimension from a test embedding
        test_embedding = await loop.run_in_executor(
            None,
            lambda: self.model.encode("test", convert_to_numpy=True)
        )
        self._dimension = len(test_embedding)
    
    async def embed(self, text: str) -> np.ndarray:
        """Embed a single text."""
        if not self.model:
            await self.load()
        
        import asyncio
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self.model.encode(text, convert_to_numpy=True)
        )
        return embedding
    
    async def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed multiple texts in batch."""
        if not self.model:
            await self.load()
        
        import asyncio
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.model.encode(
                texts,
                convert_to_numpy=True,
                batch_size=32,
                show_progress_bar=False
            )
        )
        return embeddings
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        if self._dimension is None:
            # Default for all-MiniLM-L6-v2
            return 384
        return self._dimension


def create_embedding_engine(config: dict) -> BaseEmbeddingEngine:
    """
    Factory function to create embedding engine.
    
    Args:
        config: Embedding configuration
        
    Returns:
        Embedding engine instance
    """
    provider = config.get("provider", "sentence-transformers").lower()
    
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedding(
            model_name=config.get("model_name", "all-MiniLM-L6-v2"),
            device=config.get("device", "cpu")
        )
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")
