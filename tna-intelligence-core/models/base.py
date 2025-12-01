"""
Base model interface for all LLM implementations.
All models must implement this interface for modularity.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum


class MessageRole(str, Enum):
    """Message roles for chat-based models."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    FUNCTION = "function"


@dataclass
class Message:
    """Chat message structure."""
    role: MessageRole
    content: str
    name: Optional[str] = None  # For function calls


@dataclass
class FunctionDefinition:
    """Function definition for function calling."""
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema


@dataclass
class ModelResponse:
    """Model response structure."""
    content: str
    function_calls: Optional[List[Dict[str, Any]]] = None
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None  # tokens, prompt_tokens, completion_tokens


class BaseModel(ABC):
    """
    Base interface for all LLM models.
    
    All models must implement:
    - Text generation
    - Function calling support
    - Streaming (optional)
    - Token counting
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize model with configuration.
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.model_name = config.get("model_name", "")
        self.max_tokens = config.get("max_tokens", 2048)
        self.temperature = config.get("temperature", 0.7)
        self.use_function_calling = config.get("use_function_calling", False)
        self._loaded = False
    
    @abstractmethod
    async def load(self) -> None:
        """
        Load model into memory.
        
        Raises:
            ModelLoadError: If model loading fails
        """
        pass
    
    @abstractmethod
    async def unload(self) -> None:
        """Unload model from memory."""
        pass
    
    @abstractmethod
    async def generate(
        self,
        messages: List[Message],
        functions: Optional[List[FunctionDefinition]] = None,
        **kwargs
    ) -> ModelResponse:
        """
        Generate response from model.
        
        Args:
            messages: List of chat messages
            functions: Optional list of function definitions for function calling
            **kwargs: Additional model-specific parameters
            
        Returns:
            ModelResponse with generated content
            
        Raises:
            GenerationError: If generation fails
        """
        pass
    
    @abstractmethod
    async def generate_stream(
        self,
        messages: List[Message],
        functions: Optional[List[FunctionDefinition]] = None,
        **kwargs
    ) -> Any:
        """
        Generate streaming response from model.
        
        Args:
            messages: List of chat messages
            functions: Optional list of function definitions
            **kwargs: Additional parameters
            
        Yields:
            Chunks of generated text
            
        Raises:
            GenerationError: If generation fails
        """
        pass
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        pass
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.load()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.unload()


class ModelError(Exception):
    """Base exception for model errors."""
    pass


class ModelLoadError(ModelError):
    """Raised when model loading fails."""
    pass


class GenerationError(ModelError):
    """Raised when text generation fails."""
    pass
