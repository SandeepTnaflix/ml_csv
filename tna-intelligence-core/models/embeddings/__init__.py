"""
Embedding Implementations
=========================

Modular embedding implementations:
- SentenceTransformers: Local embedding models
- OpenAI: OpenAI API embeddings
"""

from models.embeddings.sentence_transformers import SentenceTransformerEmbedding
from models.embeddings.openai import OpenAIEmbedding

__all__ = [
    "SentenceTransformerEmbedding",
    "OpenAIEmbedding",
]
