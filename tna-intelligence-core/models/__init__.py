"""
Model interfaces and implementations for TNA Intelligence Core.
"""

from .base import ModelInterface
from .ollama_model import OllamaModel
from .transformers_model import TransformersModel

__all__ = ["ModelInterface", "OllamaModel", "TransformersModel"]
