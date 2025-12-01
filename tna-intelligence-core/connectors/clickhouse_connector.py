"""
ClickHouse connector for view patterns and heatmap data.
"""

import asyncio
from typing import Any, Dict, List, Optional
from config import get_config
from .base import ConnectorInterface


class ClickHouseConnector(ConnectorInterface):
    """
    Async ClickHouse connector supporting both HTTP and native protocols.
    
    Handles view patterns, heatmaps, and analytics queries efficiently.
    """
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        database: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        use_native: bool = False,
        connection_pool_size: int = 10
    ):
        """
        Initialize ClickHouse connector.
        
        Args:
            host: ClickHouse host
            port: ClickHouse port
            database: Database name
            username: Username
            password: Password
            use_native: Use native protocol instead of HTTP
            connection_pool_size: Connection pool size
        """
        config = get_config()
        db_config = config.databases.get("clickhouse", {})
        
        self.host = host or db_config.host if isinstance(db_config, dict) else getattr(db_config, 'host', 'localhost')
        self.port = port or (db_config.port if isinstance(db_config, dict) else getattr(db_config, 'port', 8123))
        self.database = database or (db_config.database if isinstance(db_config, dict) else getattr(db_config, 'database', 'default'))
        self.username = username or (db_config.username if isinstance(db_config, dict) else getattr(db_config, 'username', 'default'))
        self.password = password or (db_config.password if isinstance(db_config, dict) else getattr(db_config, 'password', ''))
        self.use_native = use_native or (db_config.use_native if isinstance(db_config, dict) else getattr(db_config, 'use_native', False))
        self.connection_pool_size = connection_pool_size
        
        self._client = None
        self._pool = None
        self._connected = False
    
    async def connect(self) -> None:
        """
        Establish connection to ClickHouse.
        
        Raises:
            ConnectionError: If connection fails
        """
        try:
            if self.use_native:
                # Use native protocol (async-clickhouse or clickhouse-driver)
                try:
                    from clickhouse_connect import get_client
                    self._client = get_client(
                        host=self.host,
                        port=self.port,
                        username=self.username,
                        password=self.password,
                        database=self.database
                    )
                except ImportError:
                    # Fallback to HTTP if native driver not available
                    self.use_native = False
                    await self.connect()
                    return
            else:
                # Use HTTP protocol (aiohttp)
                import aiohttp
                self._session = aiohttp.ClientSession()
                self._base_url = f"http://{self.host}:{self.port}"
            
            self._connected = True
        except Exception as e:
            self._connected = False
            raise ConnectionError(f"Failed to connect to ClickHouse: {e}")
    
    async def disconnect(self) -> None:
        """Close ClickHouse connection."""
        if self.use_native and self._client:
            self._client.close()
        elif hasattr(self, '_session') and self._session:
            await self._session.close()
        
        self._connected = False
    
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute a query and return results.
        
        Args:
            query: SQL query string
            parameters: Optional query parameters (for parameterized queries)
            
        Returns:
            List of result dictionaries
        """
        if not self._connected:
            await self.connect()
        
        try:
            if self.use_native:
                # Native protocol
                result = self._client.query(query, parameters=parameters)
                columns = result.column_names
                rows = result.result_rows
                return [dict(zip(columns, row)) for row in rows]
            else:
                # HTTP protocol
                url = f"{self._base_url}/?database={self.database}"
                auth = aiohttp.BasicAuth(self.username, self.password) if self.password else None
                
                async with self._session.post(
                    url,
                    data=query,
                    auth=auth
                ) as response:
                    response.raise_for_status()
                    text = await response.text()
                    
                    # Parse TSV response
                    lines = text.strip().split('\n')
                    if not lines or not lines[0]:
                        return []
                    
                    # First line is header
                    headers = lines[0].split('\t')
                    results = []
                    for line in lines[1:]:
                        if line.strip():
                            values = line.split('\t')
                            results.append(dict(zip(headers, values)))
                    
                    return results
        except Exception as e:
            raise RuntimeError(f"Query execution failed: {e}")
    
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
        if not self._connected:
            await self.connect()
        
        total_affected = 0
        for params in parameters_list:
            # For ClickHouse, we'll execute inserts in batch
            # This is a simplified version - in production, use INSERT with VALUES
            await self.execute_query(query, params)
            total_affected += 1
        
        return total_affected
    
    def is_connected(self) -> bool:
        """
        Check if connection is active.
        
        Returns:
            True if connected, False otherwise
        """
        return self._connected
    
    async def get_view_patterns(
        self,
        video_id: Optional[str] = None,
        time_range: Optional[tuple] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Get view patterns for a video or time range.
        
        Args:
            video_id: Optional video ID to filter
            time_range: Optional (start_time, end_time) tuple
            limit: Maximum number of results
            
        Returns:
            List of view pattern records
        """
        query = "SELECT * FROM view_patterns WHERE 1=1"
        params = {}
        
        if video_id:
            query += " AND video_id = {video_id:String}"
            params['video_id'] = video_id
        
        if time_range:
            query += " AND timestamp >= {start_time:DateTime} AND timestamp <= {end_time:DateTime}"
            params['start_time'] = time_range[0]
            params['end_time'] = time_range[1]
        
        query += f" ORDER BY timestamp DESC LIMIT {limit}"
        
        return await self.execute_query(query, params)
    
    async def get_heatmap_data(
        self,
        video_id: str,
        resolution: str = "hour"
    ) -> List[Dict[str, Any]]:
        """
        Get heatmap data for a video.
        
        Args:
            video_id: Video ID
            resolution: Time resolution (minute, hour, day)
            
        Returns:
            List of heatmap data points
        """
        query = f"""
        SELECT 
            toStartOf{resolution.capitalize()}(timestamp) as time_bucket,
            count(*) as view_count,
            avg(duration) as avg_duration
        FROM view_patterns
        WHERE video_id = {{video_id:String}}
        GROUP BY time_bucket
        ORDER BY time_bucket
        """
        
        return await self.execute_query(query, {"video_id": video_id})
