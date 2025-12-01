"""
MySQL connector implementation with async support.
Uses aiomysql for efficient async database operations.
"""

import asyncio
from typing import Any, Dict, List, Optional, AsyncIterator
import time
import aiomysql
from aiomysql import Pool, Connection

from .base import BaseConnector, QueryResult, ConnectionError, QueryError


class MySQLConnector(BaseConnector):
    """
    MySQL connector with async support and connection pooling.
    
    Features:
    - Async operations with aiomysql
    - Connection pooling for performance
    - Streaming queries for large datasets
    - Parameterized queries for security
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize MySQL connector.
        
        Args:
            config: Configuration dict with keys:
                - host: MySQL host
                - port: MySQL port (default: 3306)
                - database: Database name
                - user: Username
                - password: Password
                - pool_size: Connection pool size
                - max_overflow: Maximum overflow connections
        """
        super().__init__(config)
        self.pool: Optional[Pool] = None
        self.host = config.get("host", "localhost")
        self.port = config.get("port", 3306)
        self.database = config.get("database", "")
        self.user = config.get("user", "root")
        self.password = config.get("password", "")
        self.pool_size = config.get("pool_size", 10)
        self.max_overflow = config.get("max_overflow", 20)
    
    async def connect(self) -> None:
        """
        Establish connection pool to MySQL.
        
        Raises:
            ConnectionError: If connection fails
        """
        try:
            self.pool = await aiomysql.create_pool(
                host=self.host,
                port=self.port,
                db=self.database,
                user=self.user,
                password=self.password,
                minsize=1,
                maxsize=self.pool_size + self.max_overflow,
                autocommit=True,
                pool_recycle=3600  # Recycle connections after 1 hour
            )
            # Test connection
            async with self.pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
            self._connected = True
        except Exception as e:
            raise ConnectionError(f"Failed to connect to MySQL: {str(e)}") from e
    
    async def disconnect(self) -> None:
        """Close MySQL connection pool."""
        if self.pool:
            self.pool.close()
            await self.pool.wait_closed()
            self.pool = None
            self._connected = False
    
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> QueryResult:
        """
        Execute a MySQL query.
        
        Args:
            query: SQL query string
            parameters: Optional query parameters (dict or tuple)
            
        Returns:
            QueryResult with data and metadata
            
        Raises:
            QueryError: If query execution fails
        """
        if not self._connected or not self.pool:
            raise ConnectionError("Not connected to MySQL")
        
        start_time = time.time()
        
        try:
            async with self.pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    if parameters:
                        await cur.execute(query, parameters)
                    else:
                        await cur.execute(query)
                    
                    rows = await cur.fetchall()
                    columns = [desc[0] for desc in cur.description] if cur.description else []
                    
                    execution_time = (time.time() - start_time) * 1000  # Convert to ms
                    
                    return QueryResult(
                        data=rows if rows else [],
                        columns=columns,
                        row_count=len(rows) if rows else 0,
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
        async with self.pool.acquire() as conn:
            for i, query in enumerate(queries):
                params = parameters[i] if parameters and i < len(parameters) else None
                start_time = time.time()
                
                try:
                    async with conn.cursor(aiomysql.DictCursor) as cur:
                        if params:
                            await cur.execute(query, params)
                        else:
                            await cur.execute(query)
                        
                        rows = await cur.fetchall()
                        columns = [desc[0] for desc in cur.description] if cur.description else []
                        execution_time = (time.time() - start_time) * 1000
                        
                        results.append(QueryResult(
                            data=rows if rows else [],
                            columns=columns,
                            row_count=len(rows) if rows else 0,
                            execution_time_ms=execution_time
                        ))
                except Exception as e:
                    raise QueryError(f"Batch query {i} failed: {str(e)}") from e
        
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
            query: SQL query string
            parameters: Optional query parameters
            chunk_size: Number of rows per chunk
            
        Yields:
            Chunks of rows as dictionaries
        """
        if not self._connected or not self.pool:
            raise ConnectionError("Not connected to MySQL")
        
        try:
            async with self.pool.acquire() as conn:
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    if parameters:
                        await cur.execute(query, parameters)
                    else:
                        await cur.execute(query)
                    
                    chunk = []
                    while True:
                        rows = await cur.fetchmany(chunk_size)
                        if not rows:
                            break
                        
                        chunk.extend(rows)
                        if len(chunk) >= chunk_size:
                            yield chunk
                            chunk = []
                    
                    # Yield remaining rows
                    if chunk:
                        yield chunk
                        
        except Exception as e:
            raise QueryError(f"Streaming query failed: {str(e)}") from e
    
    async def get_video_metadata(
        self,
        video_id: Optional[int] = None,
        limit: int = 100
    ) -> QueryResult:
        """
        Get video metadata from MySQL.
        
        Args:
            video_id: Optional specific video ID
            limit: Maximum number of results
            
        Returns:
            QueryResult with video metadata
        """
        if video_id:
            query = """
            SELECT 
                video_id,
                title,
                description,
                duration,
                upload_date,
                category_id,
                tags,
                view_count,
                like_count,
                created_at,
                updated_at
            FROM videos
            WHERE video_id = %(video_id)s
            """
            params = {"video_id": video_id}
        else:
            query = f"""
            SELECT 
                video_id,
                title,
                description,
                duration,
                upload_date,
                category_id,
                tags,
                view_count,
                like_count,
                created_at,
                updated_at
            FROM videos
            ORDER BY created_at DESC
            LIMIT {limit}
            """
            params = None
        
        return await self.execute_query(query, params)
    
    async def get_video_tags(self, video_id: int) -> QueryResult:
        """
        Get tags for a specific video.
        
        Args:
            video_id: Video ID
            
        Returns:
            QueryResult with tag data
        """
        query = """
        SELECT 
            t.tag_id,
            t.tag_name,
            t.category,
            vt.confidence,
            vt.created_at
        FROM video_tags vt
        JOIN tags t ON vt.tag_id = t.tag_id
        WHERE vt.video_id = %(video_id)s
        ORDER BY vt.confidence DESC
        """
        
        return await self.execute_query(query, {"video_id": video_id})
