"""
Base agent interface for all agent implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from ..models import BaseModel, Message, MessageRole
from ..connectors import BaseConnector


@dataclass
class AgentResponse:
    """Agent response structure."""
    content: str
    metadata: Dict[str, Any]
    function_calls: Optional[List[Dict[str, Any]]] = None
    reasoning_steps: Optional[List[str]] = None


class BaseAgent(ABC):
    """
    Base interface for all agents.
    
    All agents must implement:
    - Process requests
    - Function calling (if supported)
    - Error handling
    """
    
    def __init__(
        self,
        model: BaseModel,
        connectors: Dict[str, BaseConnector],
        config: Dict[str, Any]
    ):
        """
        Initialize agent.
        
        Args:
            model: LLM model instance
            connectors: Dictionary of connector instances (keyed by name)
            config: Agent-specific configuration
        """
        self.model = model
        self.connectors = connectors
        self.config = config
        self.name = self.__class__.__name__
    
    @abstractmethod
    async def process(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """
        Process a query and return response.
        
        Args:
            query: User query or input
            context: Optional context dictionary
            
        Returns:
            AgentResponse with results and metadata
        """
        pass
    
    def _create_system_message(self) -> Message:
        """
        Create system message for the agent.
        
        Returns:
            System message
        """
        return Message(
            role=MessageRole.SYSTEM,
            content=f"You are {self.name}, a specialized AI agent for TNAflix data analysis."
        )
    
    def _create_user_message(self, content: str) -> Message:
        """
        Create user message.
        
        Args:
            content: Message content
            
        Returns:
            User message
        """
        return Message(role=MessageRole.USER, content=content)


class AgentError(Exception):
    """Base exception for agent errors."""
    pass
