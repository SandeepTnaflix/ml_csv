"""
Base agent interface for all agents.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from models.base import ModelInterface


class AgentInterface(ABC):
    """
    Abstract base class for all agents.
    
    Agents are specialized modules that perform specific tasks
    using the model and available tools.
    """
    
    def __init__(self, model: ModelInterface):
        """
        Initialize agent.
        
        Args:
            model: Model interface for LLM operations
        """
        self.model = model
    
    @abstractmethod
    async def execute(
        self,
        input_data: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute the agent's main task.
        
        Args:
            input_data: Input data dictionary
            **kwargs: Additional parameters
            
        Returns:
            Result dictionary
        """
        pass
    
    @abstractmethod
    def get_available_functions(self) -> list:
        """
        Get list of available functions for this agent.
        
        Returns:
            List of function definitions (OpenAI format)
        """
        pass
