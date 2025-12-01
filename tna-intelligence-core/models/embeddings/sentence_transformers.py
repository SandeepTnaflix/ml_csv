"""
Sentence Transformers Embedding
===============================

Local embedding using Sentence Transformers.

Supports:
- all-MiniLM-L6-v2
- all-mpnet-base-v2
- multilingual-e5-large
- Any compatible model

Usage:
    from models.embeddings import SentenceTransformerEmbedding
    from core.config import get_config
    
    config = get_config()
    embedding = SentenceTransformerEmbedding(config.model.embedding)
    
    async with embedding:
        result = await embedding.embed(["document 1", "document 2"])
"""

import asyncio
import logging
from typing import Any, List, Optional, Union

from models.base import BaseEmbedding, EmbeddingResult, ModelStatus
from core.config import EmbeddingConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedding(BaseEmbedding):
    """
    Sentence Transformers based embedding.
    
    Local embedding model using the sentence-transformers library.
    """
    
    def __init__(self, config: EmbeddingConfig):
        """
        Initialize the Sentence Transformer embedding.
        
        Args:
            config: Embedding configuration
        """
        super().__init__(config)
        self._dimensions: int = 0
        self._device = None
    
    @property
    def dimensions(self) -> int:
        """Get embedding dimensions."""
        return self._dimensions
    
    async def load(self) -> bool:
        """
        Load the embedding model.
        
        Returns:
            True if successfully loaded
        """
        self._set_status(ModelStatus.LOADING)
        
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            
            # Determine device
            if self.config.device == "auto":
                if torch.cuda.is_available():
                    self._device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self._device = "mps"
                else:
                    self._device = "cpu"
            else:
                self._device = self.config.device
            
            logger.info(f"Loading embedding model: {self.config.model_name}")
            
            # Load in executor
            loop = asyncio.get_event_loop()
            self._model = await loop.run_in_executor(
                None,
                lambda: SentenceTransformer(
                    self.config.model_name,
                    device=self._device
                )
            )
            
            # Get dimensions
            self._dimensions = self._model.get_sentence_embedding_dimension()
            
            self._set_status(ModelStatus.LOADED)
            logger.info(
                f"Embedding model loaded: {self._dimensions}d on {self._device}"
            )
            return True
            
        except ImportError:
            error = "sentence-transformers package not installed"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to load embedding model: {e}"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise RuntimeError(error)
    
    async def unload(self) -> None:
        """Unload the embedding model."""
        if self._model is not None:
            del self._model
            self._model = None
            
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        
        self._set_status(ModelStatus.UNLOADED)
        logger.info("Embedding model unloaded")
    
    async def embed(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = False,
        **kwargs
    ) -> EmbeddingResult:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            batch_size: Override default batch size
            show_progress: Show progress bar
            **kwargs: Additional parameters
            
        Returns:
            EmbeddingResult with embedding vectors
        """
        if not self.is_loaded:
            await self.load()
        
        # Normalize input
        if isinstance(texts, str):
            texts = [texts]
        
        batch_size = batch_size or self.config.batch_size
        
        try:
            loop = asyncio.get_event_loop()
            
            def encode():
                embeddings = self._model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress,
                    normalize_embeddings=self.config.normalize,
                    convert_to_numpy=True
                )
                return embeddings.tolist()
            
            embeddings = await loop.run_in_executor(None, encode)
            
            return EmbeddingResult(
                embeddings=embeddings,
                model=self.config.model_name,
                dimensions=self._dimensions,
                usage={"total_tokens": sum(len(t.split()) for t in texts)}
            )
            
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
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
        
        Handles batching for large document sets.
        
        Args:
            texts: List of document texts
            batch_size: Override batch size
            **kwargs: Additional parameters
            
        Returns:
            List of embedding vectors
        """
        result = await self.embed(
            texts,
            batch_size=batch_size,
            show_progress=len(texts) > 100,
            **kwargs
        )
        return result.embeddings


# Register with the component registry
def _register():
    """Register the Sentence Transformer embedding."""
    registry = get_registry()
    registry.register_embedding("sentence-transformers", SentenceTransformerEmbedding)

_register()
