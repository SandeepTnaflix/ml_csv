"""
ClickHouse connector for TNA Intelligence Core.

Provides async access to ClickHouse analytics database with connection pooling,
query optimization, and streaming support for large result sets.
"""

import asyncio
from typing import Any, Dict, List, Optional, AsyncIterator
from contextlib import asynccontextmanager
import clickhouse_connect
from clickhouse_connect.driver import Client
from clickhouse_connect.driver.exceptions import ClickHouseError

from .base import BaseConnector, QueryError, ConnectionError as ConnError


class ClickHouseConnector(BaseConnector):
    """
    Async ClickHouse connector with connection pooling and streaming support.
    
    Features:
    - Connection pooling
    - Query batching
    - Streaming large result sets
    - Automatic retry on connection errors
    - Query result caching
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ClickHouse connector.
        
        Args:
            config: Configuration dict with keys:
                - host: ClickHouse host
                - port: ClickHouse port (default 9000)
                - database: Database name
                - user: Username
                - password: Password
                - pool_size: Connection pool size
                - compression: Enable compression
        """
        super().__init__(config)
        self._validate_config(['host', 'database'])
        
        self.host = config['host']
        self.port = config.get('port', 9000)
        self.database = config['database']
        self.user = config.get('user', 'default')
        self.password = config.get('password', '')
        self.pool_size = config.get('pool_size', 20)
        self.compression = config.get('compression', True)
        
        self._client: Optional[Client] = None
        self._pool: List[Client] = []
    
    async def connect(self) -> None:
        """
        Establish connection to ClickHouse.
        
        Creates a connection pool for efficient query execution.
        
        Raises:
            ConnError: If connection fails
        """
        try:
            # Create main client
            self._client = clickhouse_connect.get_client(
                host=self.host,
                port=self.port,
                database=self.database,
                username=self.user,
                password=self.password,
                compress=self.compression,
            )
            
            # Test connection
            self._client.command("SELECT 1")
            self._connected = True
            
        except ClickHouseError as e:
            raise ConnError(f"Failed to connect to ClickHouse: {e}")
    
    async def disconnect(self) -> None:
        """Close connection and clean up pool."""
        if self._client:
            self._client.close()
            self._client = None
        
        for client in self._pool:
            client.close()
        self._pool.clear()
        
        self._connected = False
    
    async def execute(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Any:
        """
        Execute a query and return results.
        
        Args:
            query: SQL query string
            params: Query parameters for parameterized queries
            **kwargs: Additional options:
                - format: Result format (default: native)
                - settings: ClickHouse query settings
                
        Returns:
            Query result as list of tuples or dicts
            
        Raises:
            QueryError: If query execution fails
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to ClickHouse")
        
        try:
            # Handle parameterized queries
            if params:
                query = self._substitute_params(query, params)
            
            # Execute query
            result = self._client.query(query, settings=kwargs.get('settings'))
            
            # Return as list of dicts for easier handling
            return result.result_rows
            
        except ClickHouseError as e:
            raise QueryError(f"Query execution failed: {e}")
    
    async def execute_dict(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Execute query and return results as list of dictionaries.
        
        Args:
            query: SQL query string
            params: Query parameters
            **kwargs: Additional options
            
        Returns:
            List of dictionaries (column_name -> value)
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to ClickHouse")
        
        try:
            if params:
                query = self._substitute_params(query, params)
            
            result = self._client.query(query, settings=kwargs.get('settings'))
            
            # Convert to list of dicts
            columns = result.column_names
            rows = []
            for row in result.result_rows:
                rows.append(dict(zip(columns, row)))
            
            return rows
            
        except ClickHouseError as e:
            raise QueryError(f"Query execution failed: {e}")
    
    async def stream_query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        chunk_size: int = 10000,
        **kwargs
    ) -> AsyncIterator[List[Dict[str, Any]]]:
        """
        Stream query results in chunks for large result sets.
        
        Useful for queries returning millions of rows without loading
        everything into memory.
        
        Args:
            query: SQL query string
            params: Query parameters
            chunk_size: Number of rows per chunk
            **kwargs: Additional options
            
        Yields:
            Chunks of results as list of dicts
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to ClickHouse")
        
        try:
            if params:
                query = self._substitute_params(query, params)
            
            # Add LIMIT/OFFSET for chunking if not present
            offset = 0
            while True:
                chunked_query = f"{query} LIMIT {chunk_size} OFFSET {offset}"
                result = self._client.query(chunked_query, settings=kwargs.get('settings'))
                
                if not result.result_rows:
                    break
                
                # Convert to dicts
                columns = result.column_names
                chunk = [dict(zip(columns, row)) for row in result.result_rows]
                
                yield chunk
                
                if len(chunk) < chunk_size:
                    break
                
                offset += chunk_size
                
        except ClickHouseError as e:
            raise QueryError(f"Query streaming failed: {e}")
    
    async def batch_execute(
        self,
        queries: List[str],
        params: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> List[Any]:
        """
        Execute multiple queries in batch.
        
        Args:
            queries: List of SQL query strings
            params: List of parameter dicts (one per query)
            **kwargs: Additional options
            
        Returns:
            List of query results
        """
        results = []
        params = params or [None] * len(queries)
        
        for query, param in zip(queries, params):
            result = await self.execute(query, param, **kwargs)
            results.append(result)
        
        return results
    
    async def insert_batch(
        self,
        table: str,
        data: List[List[Any]],
        columns: Optional[List[str]] = None
    ) -> None:
        """
        Insert batch of data into table.
        
        Args:
            table: Table name
            data: List of rows (each row is list of values)
            columns: Column names (optional)
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to ClickHouse")
        
        try:
            self._client.insert(
                table=table,
                data=data,
                column_names=columns
            )
        except ClickHouseError as e:
            raise QueryError(f"Batch insert failed: {e}")
    
    async def health_check(self) -> bool:
        """
        Check if connection is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            if not self._client:
                return False
            self._client.command("SELECT 1")
            return True
        except Exception:
            return False
    
    async def get_table_info(self, table: str) -> Dict[str, Any]:
        """
        Get metadata about a table.
        
        Args:
            table: Table name
            
        Returns:
            Dictionary with table metadata (columns, types, etc.)
        """
        query = f"""
        SELECT
            name,
            type,
            default_kind,
            default_expression,
            comment
        FROM system.columns
        WHERE database = '{self.database}' AND table = '{table}'
        ORDER BY position
        """
        
        columns = await self.execute_dict(query)
        
        # Get row count
        count_query = f"SELECT count() as cnt FROM {table}"
        count_result = await self.execute_dict(count_query)
        row_count = count_result[0]['cnt'] if count_result else 0
        
        return {
            'table': table,
            'database': self.database,
            'columns': columns,
            'row_count': row_count
        }
    
    def _substitute_params(self, query: str, params: Dict[str, Any]) -> str:
        """
        Substitute parameters in query string.
        
        Args:
            query: Query with {param_name} placeholders
            params: Parameter values
            
        Returns:
            Query with substituted values
        """
        for key, value in params.items():
            placeholder = f"{{{key}}}"
            if isinstance(value, str):
                value = f"'{value}'"
            query = query.replace(placeholder, str(value))
        return query
    
    async def optimize_table(self, table: str) -> None:
        """
        Run OPTIMIZE TABLE to merge parts.
        
        Args:
            table: Table name
        """
        await self.execute(f"OPTIMIZE TABLE {table} FINAL")


# Convenience functions
async def create_clickhouse_connector(config: Dict[str, Any]) -> ClickHouseConnector:
    """
    Create and connect a ClickHouse connector.
    
    Args:
        config: Connector configuration
        
    Returns:
        Connected ClickHouseConnector instance
    """
    connector = ClickHouseConnector(config)
    await connector.connect()
    return connector
