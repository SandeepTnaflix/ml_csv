"""
Base model interface for swappable LLM implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel


class FunctionCall(BaseModel):
    """Represents a function call request."""
    name: str
    arguments: Dict[str, Any]


class ModelResponse(BaseModel):
    """Standard model response format."""
    content: str
    function_calls: Optional[List[FunctionCall]] = None
    usage: Optional[Dict[str, int]] = None


class ModelInterface(ABC):
    """
    Abstract base class for all model implementations.
    
    This interface ensures that any model (Ollama, Transformers, etc.)
    can be swapped without changing agent code.
    """
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> ModelResponse:
        """
        Generate text completion.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional model-specific parameters
            
        Returns:
            ModelResponse with generated content
        """
        pass
    
    @abstractmethod
    async def function_call(
        self,
        prompt: str,
        functions: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs
    ) -> ModelResponse:
        """
        Generate response with function calling support.
        
        Args:
            prompt: User prompt
            functions: List of available functions (OpenAI format)
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            **kwargs: Additional model-specific parameters
            
        Returns:
            ModelResponse with content and function_calls
        """
        pass
    
    @abstractmethod
    async def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for text.
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            Single embedding vector or list of embedding vectors
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model metadata
        """
        pass
