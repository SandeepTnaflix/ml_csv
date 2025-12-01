"""
OpenAI Embedding Implementation
===============================

Embedding using the OpenAI API.

Supports:
- text-embedding-3-small
- text-embedding-3-large
- text-embedding-ada-002

Usage:
    from models.embeddings import OpenAIEmbedding
    from core.config import EmbeddingConfig
    
    config = EmbeddingConfig(provider="openai", model_name="text-embedding-3-small")
    embedding = OpenAIEmbedding(config)
    
    async with embedding:
        result = await embedding.embed(["document 1", "document 2"])
"""

import asyncio
import logging
import os
from typing import Any, List, Optional, Union

from models.base import BaseEmbedding, EmbeddingResult, ModelStatus
from core.config import EmbeddingConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


# Known dimensions for OpenAI models
OPENAI_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedding(BaseEmbedding):
    """
    OpenAI API-based embedding.
    
    Uses the OpenAI embeddings API.
    """
    
    def __init__(self, config: EmbeddingConfig):
        """
        Initialize the OpenAI embedding.
        
        Args:
            config: Embedding configuration
        """
        super().__init__(config)
        self._client = None
        self._async_client = None
        self._dimensions: int = OPENAI_DIMENSIONS.get(config.model_name, 1536)
    
    @property
    def dimensions(self) -> int:
        """Get embedding dimensions."""
        return self._dimensions
    
    async def load(self) -> bool:
        """
        Initialize the OpenAI client.
        
        Returns:
            True if successfully initialized
        """
        self._set_status(ModelStatus.LOADING)
        
        try:
            from openai import OpenAI, AsyncOpenAI
            
            # Get API key from environment
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            
            self._client = OpenAI(api_key=api_key)
            self._async_client = AsyncOpenAI(api_key=api_key)
            
            self._set_status(ModelStatus.LOADED)
            logger.info(f"OpenAI embedding client initialized: {self.config.model_name}")
            return True
            
        except ImportError:
            error = "openai package not installed"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to initialize OpenAI client: {e}"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise RuntimeError(error)
    
    async def unload(self) -> None:
        """Close the OpenAI client."""
        self._client = None
        self._async_client = None
        self._set_status(ModelStatus.UNLOADED)
        logger.info("OpenAI embedding client closed")
    
    async def embed(
        self,
        texts: Union[str, List[str]],
        **kwargs
    ) -> EmbeddingResult:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            **kwargs: Additional parameters
            
        Returns:
            EmbeddingResult with embedding vectors
        """
        if not self.is_loaded:
            await self.load()
        
        # Normalize input
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            response = await self._async_client.embeddings.create(
                input=texts,
                model=self.config.model_name,
                **kwargs
            )
            
            # Extract embeddings in order
            embeddings = [data.embedding for data in response.data]
            
            return EmbeddingResult(
                embeddings=embeddings,
                model=response.model,
                dimensions=len(embeddings[0]) if embeddings else self._dimensions,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            )
            
        except Exception as e:
            logger.error(f"OpenAI embedding failed: {e}")
            raise RuntimeError(f"Embedding failed: {e}")
    
    async def embed_query(self, text: str, **kwargs) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            text: Query text
            **kwargs: Additional parameters
            
        Returns:
            Embedding vector
        """
        result = await self.embed(text, **kwargs)
        return result.embeddings[0]
    
    async def embed_documents(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        **kwargs
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        
        Handles batching for large document sets (OpenAI limit: ~8000 tokens per request).
        
        Args:
            texts: List of document texts
            batch_size: Override batch size (default 100)
            **kwargs: Additional parameters
            
        Returns:
            List of embedding vectors
        """
        batch_size = batch_size or self.config.batch_size or 100
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            result = await self.embed(batch, **kwargs)
            all_embeddings.extend(result.embeddings)
        
        return all_embeddings


# Register with the component registry
def _register():
    """Register the OpenAI embedding."""
    registry = get_registry()
    registry.register_embedding("openai", OpenAIEmbedding)

_register()
