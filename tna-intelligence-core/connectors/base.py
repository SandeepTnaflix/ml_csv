"""
Base connector interface for all data source connectors.
All connectors must implement this interface for modularity.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, AsyncIterator
from dataclasses import dataclass


@dataclass
class QueryResult:
    """Result container for database queries."""
    data: List[Dict[str, Any]]
    columns: List[str]
    row_count: int
    execution_time_ms: float


class BaseConnector(ABC):
    """
    Base interface for all data connectors.
    
    All connectors must implement:
    - Async connection management
    - Query execution
    - Connection pooling
    - Error handling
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
        Establish connection to data source.
        
        Raises:
            ConnectionError: If connection fails
        """
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Close connection to data source."""
        pass
    
    @abstractmethod
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> QueryResult:
        """
        Execute a query and return results.
        
        Args:
            query: SQL or query string
            parameters: Optional query parameters
            
        Returns:
            QueryResult with data, columns, row count, and execution time
            
        Raises:
            QueryError: If query execution fails
        """
        pass
    
    @abstractmethod
    async def execute_batch(
        self,
        queries: List[str],
        parameters: Optional[List[Dict[str, Any]]] = None
    ) -> List[QueryResult]:
        """
        Execute multiple queries in batch.
        
        Args:
            queries: List of query strings
            parameters: Optional list of parameter dictionaries
            
        Returns:
            List of QueryResult objects
        """
        pass
    
    @abstractmethod
    async def stream_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
        chunk_size: int = 1000
    ) -> AsyncIterator[List[Dict[str, Any]]]:
        """
        Stream query results in chunks for large datasets.
        
        Args:
            query: SQL or query string
            parameters: Optional query parameters
            chunk_size: Number of rows per chunk
            
        Yields:
            Chunks of rows as dictionaries
        """
        pass
    
    @property
    def is_connected(self) -> bool:
        """Check if connector is currently connected."""
        return self._connected
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.disconnect()


class ConnectorError(Exception):
    """Base exception for connector errors."""
    pass


class ConnectionError(ConnectorError):
    """Raised when connection fails."""
    pass


class QueryError(ConnectorError):
    """Raised when query execution fails."""
    pass
