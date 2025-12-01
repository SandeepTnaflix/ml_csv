"""
Base Connector Interface
========================

Abstract base class for all data connectors.

All connectors must implement:
- connect(): Establish connection
- disconnect(): Close connection
- health_check(): Verify connectivity
- query(): Execute queries

Usage:
    class MyConnector(BaseConnector):
        async def connect(self):
            ...
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, TypeVar, Generic
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ConnectorStatus(Enum):
    """Connector connection status."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"


@dataclass
class ConnectorResult:
    """
    Result from a connector query.
    
    Provides a consistent interface for query results across all connectors.
    """
    success: bool
    data: Any = None
    error: Optional[str] = None
    row_count: int = 0
    execution_time_ms: float = 0.0
    query: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def success_result(
        cls,
        data: Any,
        row_count: int = 0,
        execution_time_ms: float = 0.0,
        metadata: Optional[Dict] = None
    ) -> "ConnectorResult":
        """Create a successful result."""
        return cls(
            success=True,
            data=data,
            row_count=row_count,
            execution_time_ms=execution_time_ms,
            metadata=metadata or {}
        )
    
    @classmethod
    def error_result(
        cls,
        error: str,
        query: Optional[str] = None
    ) -> "ConnectorResult":
        """Create an error result."""
        return cls(
            success=False,
            error=error,
            query=query
        )


@dataclass
class QueryOptions:
    """Options for query execution."""
    timeout: int = 30  # seconds
    max_rows: Optional[int] = None
    use_cache: bool = True
    format: str = "dict"  # dict, dataframe, raw


T = TypeVar('T')


class BaseConnector(ABC, Generic[T]):
    """
    Abstract base class for all data connectors.
    
    Provides a consistent interface for:
    - Connection management
    - Query execution
    - Health checking
    - Error handling
    
    Subclasses must implement all abstract methods.
    """
    
    def __init__(self, config: T):
        """
        Initialize the connector.
        
        Args:
            config: Connector-specific configuration
        """
        self.config = config
        self._status = ConnectorStatus.DISCONNECTED
        self._connection = None
        self._last_error: Optional[str] = None
        self._connected_at: Optional[datetime] = None
    
    @property
    def status(self) -> ConnectorStatus:
        """Get current connection status."""
        return self._status
    
    @property
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._status == ConnectorStatus.CONNECTED
    
    @abstractmethod
    async def connect(self) -> bool:
        """
        Establish connection to the data source.
        
        Returns:
            True if connection successful
            
        Raises:
            ConnectionError: If connection fails
        """
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """
        Close the connection.
        
        Should be safe to call multiple times.
        """
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if the connection is healthy.
        
        Returns:
            True if the connection is healthy
        """
        pass
    
    @abstractmethod
    async def query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        options: Optional[QueryOptions] = None
    ) -> ConnectorResult:
        """
        Execute a query against the data source.
        
        Args:
            query: Query string (SQL or connector-specific format)
            params: Query parameters for parameterized queries
            options: Query execution options
            
        Returns:
            ConnectorResult with query results
        """
        pass
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.disconnect()
    
    def _set_status(self, status: ConnectorStatus, error: Optional[str] = None):
        """Update connection status."""
        self._status = status
        if error:
            self._last_error = error
        if status == ConnectorStatus.CONNECTED:
            self._connected_at = datetime.now()
    
    async def ensure_connected(self) -> None:
        """
        Ensure the connector is connected.
        
        Automatically reconnects if disconnected.
        """
        if not self.is_connected:
            await self.connect()
    
    async def execute_batch(
        self,
        queries: List[str],
        options: Optional[QueryOptions] = None
    ) -> List[ConnectorResult]:
        """
        Execute multiple queries in batch.
        
        Args:
            queries: List of query strings
            options: Query options applied to all queries
            
        Returns:
            List of results for each query
        """
        results = []
        for query in queries:
            result = await self.query(query, options=options)
            results.append(result)
        return results
    
    def get_connection_info(self) -> Dict[str, Any]:
        """
        Get connection information.
        
        Returns:
            Dictionary with connection details
        """
        return {
            "status": self._status.value,
            "connected": self.is_connected,
            "last_error": self._last_error,
            "connected_at": self._connected_at.isoformat() if self._connected_at else None,
        }
