"""
Component Registry System
=========================

Provides a centralized registry for all swappable components:
- LLM providers
- Embedding providers
- Vector stores
- Connectors
- Agents

This enables runtime component swapping without code changes.

Usage:
    from core.registry import get_registry
    
    registry = get_registry()
    registry.register_llm("mistral", MistralLLM)
    
    llm = registry.create_llm("mistral", config)
"""

from typing import Any, Callable, Dict, Optional, Type, TypeVar
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


# Type variable for generic component types
T = TypeVar('T')


class ComponentRegistry:
    """
    Generic registry for component types.
    
    Allows registration and instantiation of component implementations
    by name, enabling runtime swapping of implementations.
    """
    
    def __init__(self, component_type: str):
        """
        Initialize the component registry.
        
        Args:
            component_type: Human-readable name for this component type
        """
        self.component_type = component_type
        self._registry: Dict[str, Type] = {}
        self._factories: Dict[str, Callable] = {}
        
    def register(
        self, 
        name: str, 
        cls: Type[T], 
        factory: Optional[Callable[..., T]] = None
    ) -> None:
        """
        Register a component implementation.
        
        Args:
            name: Unique identifier for this implementation
            cls: The class to register
            factory: Optional factory function for custom instantiation
        """
        if name in self._registry:
            logger.warning(
                f"Overwriting existing {self.component_type} registration: {name}"
            )
        
        self._registry[name] = cls
        if factory:
            self._factories[name] = factory
            
        logger.debug(f"Registered {self.component_type}: {name}")
    
    def get(self, name: str) -> Optional[Type[T]]:
        """
        Get a registered component class by name.
        
        Args:
            name: The registered name
            
        Returns:
            The registered class or None
        """
        return self._registry.get(name)
    
    def create(self, name: str, *args, **kwargs) -> T:
        """
        Create an instance of a registered component.
        
        Args:
            name: The registered name
            *args: Positional arguments for instantiation
            **kwargs: Keyword arguments for instantiation
            
        Returns:
            Instance of the registered component
            
        Raises:
            KeyError: If the component is not registered
        """
        if name not in self._registry:
            available = ', '.join(self._registry.keys())
            raise KeyError(
                f"Unknown {self.component_type}: '{name}'. "
                f"Available: {available}"
            )
        
        # Use factory if available
        if name in self._factories:
            return self._factories[name](*args, **kwargs)
        
        # Default instantiation
        return self._registry[name](*args, **kwargs)
    
    def list_available(self) -> list[str]:
        """
        List all registered component names.
        
        Returns:
            List of registered names
        """
        return list(self._registry.keys())
    
    def is_registered(self, name: str) -> bool:
        """
        Check if a component is registered.
        
        Args:
            name: The name to check
            
        Returns:
            True if registered
        """
        return name in self._registry


class Registry:
    """
    Central registry for all TNA Intelligence Core components.
    
    Provides typed access to component registries:
    - LLMs
    - Embeddings
    - Vector stores
    - Connectors
    - Agents
    - Pipelines
    """
    
    def __init__(self):
        """Initialize all component registries."""
        self.llm = ComponentRegistry("LLM")
        self.embedding = ComponentRegistry("Embedding")
        self.vector_store = ComponentRegistry("VectorStore")
        self.connector = ComponentRegistry("Connector")
        self.agent = ComponentRegistry("Agent")
        self.pipeline = ComponentRegistry("Pipeline")
        self.tool = ComponentRegistry("Tool")
        
        # Auto-register built-in components
        self._register_builtins()
    
    def _register_builtins(self) -> None:
        """Register all built-in component implementations."""
        # These will be registered when the respective modules are imported
        # This method serves as a hook for eager registration if needed
        pass
    
    # ========================================================================
    # LLM Registration Shortcuts
    # ========================================================================
    
    def register_llm(
        self, 
        name: str, 
        cls: Type,
        factory: Optional[Callable] = None
    ) -> None:
        """
        Register an LLM implementation.
        
        Args:
            name: Provider name (e.g., "mistral", "phi", "openai")
            cls: LLM class implementing BaseLLM
            factory: Optional factory function
        """
        self.llm.register(name, cls, factory)
    
    def create_llm(self, name: str, *args, **kwargs):
        """Create an LLM instance by name."""
        return self.llm.create(name, *args, **kwargs)
    
    # ========================================================================
    # Embedding Registration Shortcuts
    # ========================================================================
    
    def register_embedding(
        self, 
        name: str, 
        cls: Type,
        factory: Optional[Callable] = None
    ) -> None:
        """
        Register an embedding implementation.
        
        Args:
            name: Provider name (e.g., "sentence-transformers", "openai")
            cls: Embedding class implementing BaseEmbedding
            factory: Optional factory function
        """
        self.embedding.register(name, cls, factory)
    
    def create_embedding(self, name: str, *args, **kwargs):
        """Create an embedding instance by name."""
        return self.embedding.create(name, *args, **kwargs)
    
    # ========================================================================
    # Vector Store Registration Shortcuts
    # ========================================================================
    
    def register_vector_store(
        self, 
        name: str, 
        cls: Type,
        factory: Optional[Callable] = None
    ) -> None:
        """
        Register a vector store implementation.
        
        Args:
            name: Provider name (e.g., "chroma", "lancedb", "milvus")
            cls: VectorStore class implementing BaseVectorStore
            factory: Optional factory function
        """
        self.vector_store.register(name, cls, factory)
    
    def create_vector_store(self, name: str, *args, **kwargs):
        """Create a vector store instance by name."""
        return self.vector_store.create(name, *args, **kwargs)
    
    # ========================================================================
    # Connector Registration Shortcuts
    # ========================================================================
    
    def register_connector(
        self, 
        name: str, 
        cls: Type,
        factory: Optional[Callable] = None
    ) -> None:
        """
        Register a connector implementation.
        
        Args:
            name: Connector name (e.g., "clickhouse", "mysql")
            cls: Connector class implementing BaseConnector
            factory: Optional factory function
        """
        self.connector.register(name, cls, factory)
    
    def create_connector(self, name: str, *args, **kwargs):
        """Create a connector instance by name."""
        return self.connector.create(name, *args, **kwargs)
    
    # ========================================================================
    # Agent Registration Shortcuts
    # ========================================================================
    
    def register_agent(
        self, 
        name: str, 
        cls: Type,
        factory: Optional[Callable] = None
    ) -> None:
        """
        Register an agent implementation.
        
        Args:
            name: Agent name (e.g., "dataset_intelligence", "metadata")
            cls: Agent class implementing BaseAgent
            factory: Optional factory function
        """
        self.agent.register(name, cls, factory)
    
    def create_agent(self, name: str, *args, **kwargs):
        """Create an agent instance by name."""
        return self.agent.create(name, *args, **kwargs)
    
    # ========================================================================
    # Tool Registration Shortcuts
    # ========================================================================
    
    def register_tool(
        self, 
        name: str, 
        cls: Type,
        factory: Optional[Callable] = None
    ) -> None:
        """
        Register a tool implementation.
        
        Args:
            name: Tool name (e.g., "query_metadata", "analyze_patterns")
            cls: Tool class implementing BaseTool
            factory: Optional factory function
        """
        self.tool.register(name, cls, factory)
    
    def create_tool(self, name: str, *args, **kwargs):
        """Create a tool instance by name."""
        return self.tool.create(name, *args, **kwargs)


# ============================================================================
# Global Registry Instance
# ============================================================================

_registry: Optional[Registry] = None


def get_registry() -> Registry:
    """
    Get the global registry instance.
    
    Returns:
        Global Registry instance
        
    Usage:
        from core.registry import get_registry
        
        registry = get_registry()
        llm = registry.create_llm("mistral", config=config)
    """
    global _registry
    
    if _registry is None:
        _registry = Registry()
        
    return _registry


def register_component(component_type: str, name: str):
    """
    Decorator for registering components.
    
    Args:
        component_type: Type of component ("llm", "embedding", etc.)
        name: Registration name
        
    Usage:
        @register_component("llm", "mistral")
        class MistralLLM(BaseLLM):
            pass
    """
    def decorator(cls):
        registry = get_registry()
        component_registry = getattr(registry, component_type, None)
        
        if component_registry is None:
            raise ValueError(f"Unknown component type: {component_type}")
        
        component_registry.register(name, cls)
        return cls
    
    return decorator
