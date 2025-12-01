"""
Base Model Interfaces
=====================

Abstract base classes for all model implementations.

All model implementations must inherit from these bases:
- BaseLLM: For language model generation
- BaseEmbedding: For text embedding generation
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    """Model loading status."""
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


@dataclass
class LLMResponse:
    """
    Response from an LLM generation.
    
    Contains the generated text and metadata about the generation.
    """
    text: str
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    usage: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def prompt_tokens(self) -> int:
        """Number of tokens in the prompt."""
        return self.usage.get("prompt_tokens", 0)
    
    @property
    def completion_tokens(self) -> int:
        """Number of tokens in the completion."""
        return self.usage.get("completion_tokens", 0)
    
    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.usage.get("total_tokens", 0)


@dataclass
class EmbeddingResult:
    """
    Result from embedding generation.
    
    Contains the embedding vectors and metadata.
    """
    embeddings: List[List[float]]
    model: Optional[str] = None
    dimensions: int = 0
    usage: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Set dimensions from first embedding."""
        if self.embeddings and not self.dimensions:
            self.dimensions = len(self.embeddings[0])


@dataclass
class Message:
    """Chat message for conversation-style LLMs."""
    role: str  # "system", "user", "assistant"
    content: str
    name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary format."""
        d = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        return d


class BaseLLM(ABC):
    """
    Abstract base class for Language Model implementations.
    
    All LLM implementations must provide:
    - generate(): Synchronous text generation
    - generate_async(): Async text generation
    - chat(): Chat-style generation with messages
    - stream(): Streaming generation
    """
    
    def __init__(self, config: Any):
        """
        Initialize the LLM.
        
        Args:
            config: LLM configuration
        """
        self.config = config
        self._status = ModelStatus.UNLOADED
        self._model = None
        self._tokenizer = None
    
    @property
    def status(self) -> ModelStatus:
        """Get current model status."""
        return self._status
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._status == ModelStatus.LOADED
    
    @abstractmethod
    async def load(self) -> bool:
        """
        Load the model into memory.
        
        Returns:
            True if successfully loaded
        """
        pass
    
    @abstractmethod
    async def unload(self) -> None:
        """Unload the model from memory."""
        pass
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stop: Stop sequences
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse with generated text
        """
        pass
    
    @abstractmethod
    async def chat(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response from chat messages.
        
        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse with generated text
        """
        pass
    
    async def stream(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream generated text token by token.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Yields:
            Generated tokens as strings
        """
        # Default implementation: yield complete response
        response = await self.generate(
            prompt, 
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        yield response.text
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.load()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.unload()
    
    def _set_status(self, status: ModelStatus):
        """Update model status."""
        self._status = status


class BaseEmbedding(ABC):
    """
    Abstract base class for Embedding model implementations.
    
    All embedding implementations must provide:
    - embed(): Generate embeddings for texts
    - embed_query(): Optimized for single query embedding
    - embed_documents(): Optimized for batch document embedding
    """
    
    def __init__(self, config: Any):
        """
        Initialize the embedding model.
        
        Args:
            config: Embedding configuration
        """
        self.config = config
        self._status = ModelStatus.UNLOADED
        self._model = None
    
    @property
    def status(self) -> ModelStatus:
        """Get current model status."""
        return self._status
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._status == ModelStatus.LOADED
    
    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Get embedding dimensions."""
        pass
    
    @abstractmethod
    async def load(self) -> bool:
        """
        Load the model into memory.
        
        Returns:
            True if successfully loaded
        """
        pass
    
    @abstractmethod
    async def unload(self) -> None:
        """Unload the model from memory."""
        pass
    
    @abstractmethod
    async def embed(
        self,
        texts: Union[str, List[str]],
        **kwargs
    ) -> EmbeddingResult:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            **kwargs: Additional embedding parameters
            
        Returns:
            EmbeddingResult with embedding vectors
        """
        pass
    
    async def embed_query(self, text: str, **kwargs) -> List[float]:
        """
        Generate embedding for a single query.
        
        Optimized for single query embedding (may use different
        normalization or pooling than document embedding).
        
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
        
        Optimized for batch document embedding with automatic
        batching for large document sets.
        
        Args:
            texts: List of document texts
            batch_size: Override default batch size
            **kwargs: Additional parameters
            
        Returns:
            List of embedding vectors
        """
        result = await self.embed(texts, **kwargs)
        return result.embeddings
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.load()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.unload()
    
    def _set_status(self, status: ModelStatus):
        """Update model status."""
        self._status = status


class ToolDefinition:
    """Definition of a tool/function that can be called by the LLM."""
    
    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        required: Optional[List[str]] = None
    ):
        """
        Initialize a tool definition.
        
        Args:
            name: Tool name
            description: Tool description for the LLM
            parameters: JSON Schema for parameters
            required: List of required parameter names
        """
        self.name = name
        self.description = description
        self.parameters = parameters
        self.required = required or []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API calls."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": self.required
                }
            }
        }


@dataclass
class ToolCall:
    """A tool call made by the LLM."""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ToolResult:
    """Result of executing a tool."""
    tool_call_id: str
    result: Any
    error: Optional[str] = None
    
    @property
    def success(self) -> bool:
        """Check if tool executed successfully."""
        return self.error is None
