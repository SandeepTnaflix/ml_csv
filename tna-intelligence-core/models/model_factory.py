"""
Factory for creating model instances based on configuration.
"""

import os
import sys
from pathlib import Path
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config
from .base import ModelInterface
from .ollama_model import OllamaModel
from .transformers_model import TransformersModel


def create_model(config_override: Optional[dict] = None) -> ModelInterface:
    """
    Create a model instance based on configuration.
    
    Args:
        config_override: Optional configuration override
        
    Returns:
        ModelInterface instance
    """
    config = get_config()
    model_config = config.model
    
    if config_override:
        model_config = type(model_config)(**{**model_config.dict(), **config_override})
    
    provider = model_config.provider.lower()
    
    if provider == "ollama":
        return OllamaModel(
            model_name=model_config.model_name,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
    elif provider == "transformers":
        return TransformersModel(
            model_path=model_config.model_path or model_config.model_name,
            device=model_config.device,
            adapter_path=model_config.fine_tuning.get("adapter_path") if model_config.fine_tuning.get("enabled") else None
        )
    else:
        raise ValueError(f"Unsupported model provider: {provider}")
