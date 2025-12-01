"""
Model implementations for TNA Intelligence Core.
"""

from .base import (
    BaseModel,
    Message,
    MessageRole,
    FunctionDefinition,
    ModelResponse,
    ModelError,
    ModelLoadError,
    GenerationError
)
from .mistral import MistralModel
from .phi3 import Phi3Model
from .qwen import QwenModel


def create_model(config: dict) -> BaseModel:
    """
    Factory function to create model instance based on configuration.
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        Model instance
        
    Raises:
        ValueError: If provider not supported
    """
    provider = config.get("provider", "mistral").lower()
    
    if provider == "mistral":
        return MistralModel(config)
    elif provider == "phi3":
        return Phi3Model(config)
    elif provider == "qwen":
        return QwenModel(config)
    else:
        raise ValueError(f"Unsupported model provider: {provider}")


__all__ = [
    "BaseModel",
    "Message",
    "MessageRole",
    "FunctionDefinition",
    "ModelResponse",
    "ModelError",
    "ModelLoadError",
    "GenerationError",
    "MistralModel",
    "Phi3Model",
    "QwenModel",
    "create_model",
]
