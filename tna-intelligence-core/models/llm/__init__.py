"""
LLM Implementations
===================

Modular LLM implementations:
- HuggingFace: Local models (Mistral, Phi, Qwen)
- OpenAI: OpenAI API models
"""

from models.llm.huggingface import HuggingFaceLLM
from models.llm.openai import OpenAILLM

__all__ = [
    "HuggingFaceLLM",
    "OpenAILLM",
]
