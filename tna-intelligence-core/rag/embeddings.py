"""
Embedding generation for RAG pipeline.

Handles text embedding using various models (SentenceTransformers,
OpenAI, local models).
"""

from typing import List, Union, Dict, Any, Optional
import torch
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    """
    Embedding model wrapper.
    
    Supports:
    - SentenceTransformers models
    - OpenAI embeddings
    - Custom embedding models
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize embedding model.
        
        Args:
            config: Configuration with keys:
                - model: Model name or path
                - device: Device (cuda, cpu, mps)
                - batch_size: Batch size for encoding
                - max_length: Maximum sequence length
                - normalize: Whether to normalize embeddings
        """
        self.model_name = config.get('model', 'BAAI/bge-large-en-v1.5')
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = config.get('batch_size', 32)
        self.max_length = config.get('max_length', 512)
        self.normalize = config.get('normalize', True)
        self.cache_folder = config.get('cache_folder', './models/embeddings')
        
        self.model: Optional[SentenceTransformer] = None
        self._loaded = False
    
    async def load(self) -> None:
        """Load embedding model."""
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            cache_folder=self.cache_folder
        )
        
        # Set max sequence length
        self.model.max_seq_length = self.max_length
        
        self._loaded = True
    
    async def unload(self) -> None:
        """Unload model and free memory."""
        if self.model:
            del self.model
            self.model = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._loaded = False
    
    async def embed(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = False
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size (overrides config)
            show_progress: Show progress bar
            
        Returns:
            Single embedding or list of embeddings as numpy arrays
        """
        if not self._loaded or not self.model:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]
        
        batch_size = batch_size or self.batch_size
        
        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True
        )
        
        if is_single:
            return embeddings[0]
        return embeddings
    
    async def embed_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate embeddings for batch of texts.
        
        Args:
            texts: List of texts
            batch_size: Batch size
            
        Returns:
            Array of embeddings (shape: [len(texts), embedding_dim])
        """
        return await self.embed(texts, batch_size=batch_size)
    
    def get_embedding_dim(self) -> int:
        """
        Get embedding dimension.
        
        Returns:
            Embedding dimension
        """
        if not self._loaded or not self.model:
            raise RuntimeError("Model not loaded")
        
        return self.model.get_sentence_embedding_dimension()
    
    async def similarity(
        self,
        text1: Union[str, np.ndarray],
        text2: Union[str, np.ndarray]
    ) -> float:
        """
        Compute cosine similarity between two texts or embeddings.
        
        Args:
            text1: First text or embedding
            text2: Second text or embedding
            
        Returns:
            Cosine similarity score
        """
        # Get embeddings if needed
        if isinstance(text1, str):
            emb1 = await self.embed(text1)
        else:
            emb1 = text1
        
        if isinstance(text2, str):
            emb2 = await self.embed(text2)
        else:
            emb2 = text2
        
        # Compute cosine similarity
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
    
    async def health_check(self) -> bool:
        """
        Check if model is loaded and working.
        
        Returns:
            True if model is ready
        """
        if not self._loaded:
            return False
        
        try:
            await self.embed("test", show_progress=False)
            return True
        except Exception:
            return False


# Global embedding model instance
_global_embedding_model: Optional[EmbeddingModel] = None


async def get_global_embedding_model(config: Dict[str, Any] = None) -> EmbeddingModel:
    """
    Get or create global embedding model (singleton).
    
    Args:
        config: Embedding configuration (required on first call)
        
    Returns:
        Global embedding model instance
    """
    global _global_embedding_model
    
    if _global_embedding_model is None:
        if config is None:
            from config import get_global_config
            config = get_global_config().embeddings.model_dump()
        
        _global_embedding_model = EmbeddingModel(config)
        await _global_embedding_model.load()
    
    return _global_embedding_model


async def create_embedding_model(config: Dict[str, Any]) -> EmbeddingModel:
    """
    Create and load an embedding model.
    
    Args:
        config: Embedding configuration
        
    Returns:
        Loaded EmbeddingModel instance
    """
    model = EmbeddingModel(config)
    await model.load()
    return model
