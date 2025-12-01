"""
TNA Intelligence Core - Model Layer
====================================

Provides modular, swappable model implementations:
- LLM providers (Mistral, Phi, Qwen, OpenAI)
- Embedding providers (Sentence-Transformers, OpenAI)
- Fine-tuning utilities (QLoRA, LoRA)
"""

from models.base import BaseLLM, BaseEmbedding, LLMResponse, EmbeddingResult
from models.llm import HuggingFaceLLM, OpenAILLM
from models.embeddings import SentenceTransformerEmbedding, OpenAIEmbedding

__all__ = [
    "BaseLLM",
    "BaseEmbedding",
    "LLMResponse",
    "EmbeddingResult",
    "HuggingFaceLLM",
    "OpenAILLM",
    "SentenceTransformerEmbedding",
    "OpenAIEmbedding",
]
