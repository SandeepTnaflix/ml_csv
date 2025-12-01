"""
Base interface for all database connectors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class ConnectorInterface(ABC):
    """
    Abstract base class for all database connectors.
    
    Ensures consistent interface across different database types.
    """
    
    @abstractmethod
    async def connect(self) -> None:
        """
        Establish connection to the database.
        
        Raises:
            ConnectionError: If connection fails
        """
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Close database connection."""
        pass
    
    @abstractmethod
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute a query and return results.
        
        Args:
            query: SQL query string
            parameters: Optional query parameters
            
        Returns:
            List of result dictionaries
        """
        pass
    
    @abstractmethod
    async def execute_batch(
        self,
        query: str,
        parameters_list: List[Dict[str, Any]]
    ) -> int:
        """
        Execute a batch of queries.
        
        Args:
            query: SQL query string
            parameters_list: List of parameter dictionaries
            
        Returns:
            Number of affected rows
        """
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        """
        Check if connection is active.
        
        Returns:
            True if connected, False otherwise
        """
        pass
