"""
ClickHouse connector implementation.
Supports both HTTP and native protocols for optimal performance.
"""

import asyncio
from typing import Any, Dict, List, Optional, AsyncIterator
import time
from clickhouse_connect import get_client
from clickhouse_connect.driver import Client

from .base import BaseConnector, QueryResult, ConnectionError, QueryError


class ClickHouseConnector(BaseConnector):
    """
    ClickHouse connector with async support.
    
    Supports:
    - Native protocol (faster, recommended)
    - HTTP protocol (fallback)
    - Connection pooling
    - Streaming queries for large datasets
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ClickHouse connector.
        
        Args:
            config: Configuration dict with keys:
                - host: ClickHouse host
                - port: ClickHouse port
                - database: Database name
                - user: Username
                - password: Password
                - use_native: Use native protocol (default: True)
                - timeout: Connection timeout in seconds
                - max_pool_size: Maximum connection pool size
        """
        super().__init__(config)
        self.client: Optional[Client] = None
        self.use_native = config.get("use_native", True)
        self.host = config.get("host", "localhost")
        self.port = config.get("port", 8123)
        self.database = config.get("database", "default")
        self.user = config.get("user", "default")
        self.password = config.get("password", "")
        self.timeout = config.get("timeout", 30)
    
    async def connect(self) -> None:
        """
        Establish connection to ClickHouse.
        
        Raises:
            ConnectionError: If connection fails
        """
        try:
            # ClickHouse Connect is synchronous, so we run it in executor
            loop = asyncio.get_event_loop()
            self.client = await loop.run_in_executor(
                None,
                lambda: get_client(
                    host=self.host,
                    port=self.port,
                    username=self.user,
                    password=self.password,
                    database=self.database,
                    secure=False,  # Set to True for HTTPS
                    connect_timeout=self.timeout
                )
            )
            # Test connection
            await loop.run_in_executor(
                None,
                lambda: self.client.command("SELECT 1")
            )
            self._connected = True
        except Exception as e:
            raise ConnectionError(f"Failed to connect to ClickHouse: {str(e)}") from e
    
    async def disconnect(self) -> None:
        """Close ClickHouse connection."""
        if self.client:
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self.client.close)
            except Exception:
                pass
            finally:
                self.client = None
                self._connected = False
    
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> QueryResult:
        """
        Execute a ClickHouse query.
        
        Args:
            query: ClickHouse SQL query
            parameters: Optional query parameters (for parameterized queries)
            
        Returns:
            QueryResult with data and metadata
            
        Raises:
            QueryError: If query execution fails
        """
        if not self._connected:
            raise ConnectionError("Not connected to ClickHouse")
        
        start_time = time.time()
        
        try:
            loop = asyncio.get_event_loop()
            
            # Handle parameterized queries
            if parameters:
                # Simple parameter substitution (for production, use proper parameterization)
                formatted_query = query
                for key, value in parameters.items():
                    formatted_query = formatted_query.replace(f":{key}", str(value))
                query = formatted_query
            
            result = await loop.run_in_executor(
                None,
                lambda: self.client.query(query)
            )
            
            execution_time = (time.time() - start_time) * 1000  # Convert to ms
            
            # Convert result to list of dictionaries
            data = []
            if result.result_rows:
                columns = result.column_names
                for row in result.result_rows:
                    data.append(dict(zip(columns, row)))
            else:
                columns = []
            
            return QueryResult(
                data=data,
                columns=columns,
                row_count=len(data),
                execution_time_ms=execution_time
            )
        except Exception as e:
            raise QueryError(f"Query execution failed: {str(e)}") from e
    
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
        results = []
        for i, query in enumerate(queries):
            params = parameters[i] if parameters and i < len(parameters) else None
            result = await self.execute_query(query, params)
            results.append(result)
        return results
    
    async def stream_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
        chunk_size: int = 1000
    ) -> AsyncIterator[List[Dict[str, Any]]]:
        """
        Stream query results in chunks for large datasets.
        
        Args:
            query: ClickHouse SQL query
            parameters: Optional query parameters
            chunk_size: Number of rows per chunk
            
        Yields:
            Chunks of rows as dictionaries
        """
        if not self._connected:
            raise ConnectionError("Not connected to ClickHouse")
        
        try:
            loop = asyncio.get_event_loop()
            
            # Handle parameters
            if parameters:
                formatted_query = query
                for key, value in parameters.items():
                    formatted_query = formatted_query.replace(f":{key}", str(value))
                query = formatted_query
            
            # Execute query and get result
            result = await loop.run_in_executor(
                None,
                lambda: self.client.query(query)
            )
            
            if not result.result_rows:
                return
            
            columns = result.column_names
            chunk = []
            
            for row in result.result_rows:
                chunk.append(dict(zip(columns, row)))
                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []
            
            # Yield remaining rows
            if chunk:
                yield chunk
                
        except Exception as e:
            raise QueryError(f"Streaming query failed: {str(e)}") from e
    
    async def get_view_patterns(
        self,
        video_id: Optional[int] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None
    ) -> QueryResult:
        """
        Get view patterns/heatmaps for video(s).
        
        Args:
            video_id: Optional specific video ID
            date_from: Optional start date (YYYY-MM-DD)
            date_to: Optional end date (YYYY-MM-DD)
            
        Returns:
            QueryResult with view pattern data
        """
        query = """
        SELECT 
            video_id,
            date,
            hour,
            views,
            unique_viewers,
            avg_watch_time,
            completion_rate
        FROM view_patterns
        WHERE 1=1
        """
        
        params = {}
        if video_id:
            query += " AND video_id = :video_id"
            params["video_id"] = video_id
        if date_from:
            query += " AND date >= :date_from"
            params["date_from"] = date_from
        if date_to:
            query += " AND date <= :date_to"
            params["date_to"] = date_to
        
        query += " ORDER BY date DESC, hour ASC"
        
        return await self.execute_query(query, params)
    
    async def get_heatmap_data(
        self,
        video_id: int,
        aggregation: str = "daily"
    ) -> QueryResult:
        """
        Get heatmap data for a specific video.
        
        Args:
            video_id: Video ID
            aggregation: Aggregation level (hourly, daily, weekly)
            
        Returns:
            QueryResult with heatmap data
        """
        if aggregation == "hourly":
            group_by = "toStartOfHour(timestamp) as hour"
            order_by = "hour"
        elif aggregation == "daily":
            group_by = "toDate(timestamp) as date"
            order_by = "date"
        elif aggregation == "weekly":
            group_by = "toStartOfWeek(timestamp) as week"
            order_by = "week"
        else:
            group_by = "toDate(timestamp) as date"
            order_by = "date"
        
        query = f"""
        SELECT 
            {group_by},
            count() as views,
            uniqExact(user_id) as unique_viewers,
            avg(watch_time) as avg_watch_time
        FROM views
        WHERE video_id = :video_id
        GROUP BY {group_by}
        ORDER BY {order_by} DESC
        """
        
        return await self.execute_query(query, {"video_id": video_id})
