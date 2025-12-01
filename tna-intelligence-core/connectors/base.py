"""
Base connector interface for all database and external service connectors.

All connectors must implement this interface to ensure consistency and
enable easy swapping of implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, AsyncIterator
from contextlib import asynccontextmanager


class BaseConnector(ABC):
    """
    Abstract base class for all connectors.
    
    Provides standard interface for:
    - Connection management
    - Query execution
    - Health checks
    - Resource cleanup
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize connector with configuration.
        
        Args:
            config: Connector-specific configuration dictionary
        """
        self.config = config
        self._connected = False
    
    @abstractmethod
    async def connect(self) -> None:
        """
        Establish connection to the data source.
        
        Raises:
            ConnectionError: If connection fails
        """
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """
        Close connection and clean up resources.
        """
        pass
    
    @abstractmethod
    async def execute(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Any:
        """
        Execute a query and return results.
        
        Args:
            query: Query string or command
            params: Query parameters
            **kwargs: Additional connector-specific options
            
        Returns:
            Query results (format depends on connector)
            
        Raises:
            QueryError: If query execution fails
        """
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if connection is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        pass
    
    @abstractmethod
    async def batch_execute(
        self,
        queries: List[str],
        params: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> List[Any]:
        """
        Execute multiple queries in batch.
        
        Args:
            queries: List of query strings
            params: List of parameter dictionaries (one per query)
            **kwargs: Additional connector-specific options
            
        Returns:
            List of query results
        """
        pass
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.disconnect()
    
    @property
    def is_connected(self) -> bool:
        """Check if connector is currently connected."""
        return self._connected
    
    def _validate_config(self, required_keys: List[str]) -> None:
        """
        Validate that all required configuration keys are present.
        
        Args:
            required_keys: List of required configuration keys
            
        Raises:
            ValueError: If any required key is missing
        """
        missing = [key for key in required_keys if key not in self.config]
        if missing:
            raise ValueError(
                f"Missing required configuration keys: {', '.join(missing)}"
            )


class QueryError(Exception):
    """Exception raised when query execution fails."""
    pass


class ConnectionError(Exception):
    """Exception raised when connection fails."""
    pass
