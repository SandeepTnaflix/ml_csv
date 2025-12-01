"""
MySQL Connector
===============

Async-compatible connector for MySQL database.

Features:
- Async connection pooling (aiomysql)
- Parameterized queries
- Transaction support
- Connection health monitoring

Usage:
    from connectors.mysql import MySQLConnector
    from core.config import get_config
    
    config = get_config()
    connector = MySQLConnector(config.connectors.mysql)
    
    async with connector:
        result = await connector.query("SELECT * FROM videos WHERE id = %s", {"id": 123})
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from connectors.base import (
    BaseConnector,
    ConnectorResult,
    ConnectorStatus,
    QueryOptions
)
from core.config import MySQLConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class MySQLConnector(BaseConnector[MySQLConfig]):
    """
    MySQL database connector with async support.
    
    Optimized for:
    - High-concurrency metadata queries
    - Connection pooling
    - Efficient batch operations
    """
    
    def __init__(self, config: MySQLConfig):
        """
        Initialize the MySQL connector.
        
        Args:
            config: MySQL configuration
        """
        super().__init__(config)
        self._pool = None
    
    async def connect(self) -> bool:
        """
        Establish connection pool to MySQL.
        
        Creates an async connection pool using aiomysql.
        
        Returns:
            True if connection successful
        """
        self._set_status(ConnectorStatus.CONNECTING)
        
        try:
            import aiomysql
            
            self._pool = await aiomysql.create_pool(
                host=self.config.host,
                port=self.config.port,
                user=self.config.user,
                password=self.config.password,
                db=self.config.database,
                charset=self.config.charset,
                minsize=1,
                maxsize=self.config.pool_size,
                pool_recycle=self.config.pool_recycle,
                autocommit=True
            )
            
            # Verify connection
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
            
            self._set_status(ConnectorStatus.CONNECTED)
            logger.info(
                f"Connected to MySQL at {self.config.host}:{self.config.port}"
            )
            return True
            
        except ImportError:
            error = "aiomysql package not installed"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to connect to MySQL: {e}"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ConnectionError(error)
    
    async def disconnect(self) -> None:
        """Close the MySQL connection pool."""
        if self._pool:
            try:
                self._pool.close()
                await self._pool.wait_closed()
            except Exception as e:
                logger.warning(f"Error closing MySQL pool: {e}")
            finally:
                self._pool = None
                self._set_status(ConnectorStatus.DISCONNECTED)
                logger.info("Disconnected from MySQL")
    
    async def health_check(self) -> bool:
        """
        Check MySQL connection health.
        
        Returns:
            True if connection is healthy
        """
        if not self._pool:
            return False
            
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
                    return True
        except Exception as e:
            logger.warning(f"MySQL health check failed: {e}")
            return False
    
    async def query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        options: Optional[QueryOptions] = None
    ) -> ConnectorResult:
        """
        Execute a query against MySQL.
        
        Args:
            query: SQL query string (use %s for parameters)
            params: Query parameters (as dict or tuple)
            options: Query execution options
            
        Returns:
            ConnectorResult with query results
        """
        await self.ensure_connected()
        options = options or QueryOptions()
        
        start_time = datetime.now()
        
        try:
            import aiomysql
            
            async with self._pool.acquire() as conn:
                # Use DictCursor for dict results
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    # Convert dict params to tuple if needed
                    if isinstance(params, dict):
                        # For named parameters, convert to positional
                        await cur.execute(query, tuple(params.values()) if params else None)
                    else:
                        await cur.execute(query, params)
                    
                    # Fetch results
                    rows = await cur.fetchall()
                    row_count = cur.rowcount
                    
                    # Get column names
                    columns = [desc[0] for desc in cur.description] if cur.description else []
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data=rows,
                row_count=len(rows),
                execution_time_ms=execution_time,
                metadata={
                    "columns": columns,
                    "affected_rows": row_count,
                    "query": query
                }
            )
            
        except Exception as e:
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            logger.error(f"MySQL query failed: {e}")
            return ConnectorResult.error_result(
                error=str(e),
                query=query
            )
    
    @asynccontextmanager
    async def transaction(self):
        """
        Context manager for transactions.
        
        Usage:
            async with connector.transaction() as cur:
                await cur.execute("INSERT INTO ...")
                await cur.execute("UPDATE ...")
        """
        await self.ensure_connected()
        
        async with self._pool.acquire() as conn:
            await conn.begin()
            try:
                import aiomysql
                async with conn.cursor(aiomysql.DictCursor) as cur:
                    yield cur
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
    
    async def execute(
        self,
        query: str,
        params: Optional[Any] = None
    ) -> int:
        """
        Execute a write query (INSERT, UPDATE, DELETE).
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            Number of affected rows
        """
        await self.ensure_connected()
        
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(query, params)
                await conn.commit()
                return cur.rowcount
    
    async def execute_many(
        self,
        query: str,
        params_list: List[Any]
    ) -> int:
        """
        Execute a query with multiple parameter sets.
        
        Args:
            query: SQL query
            params_list: List of parameter tuples
            
        Returns:
            Total affected rows
        """
        await self.ensure_connected()
        
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(query, params_list)
                await conn.commit()
                return cur.rowcount
    
    # ========================================================================
    # Domain-Specific Methods
    # ========================================================================
    
    async def get_video_metadata(
        self,
        video_id: Optional[int] = None,
        video_ids: Optional[List[int]] = None,
        limit: int = 100
    ) -> ConnectorResult:
        """
        Get video metadata.
        
        Args:
            video_id: Single video ID
            video_ids: List of video IDs
            limit: Maximum rows to return
            
        Returns:
            ConnectorResult with video metadata
        """
        if video_id:
            query = """
            SELECT 
                id, title, description, duration,
                category_id, tags, upload_date,
                views, likes, dislikes
            FROM videos
            WHERE id = %s
            """
            return await self.query(query, (video_id,))
        
        elif video_ids:
            placeholders = ",".join(["%s"] * len(video_ids))
            query = f"""
            SELECT 
                id, title, description, duration,
                category_id, tags, upload_date,
                views, likes, dislikes
            FROM videos
            WHERE id IN ({placeholders})
            """
            return await self.query(query, tuple(video_ids))
        
        else:
            query = f"""
            SELECT 
                id, title, description, duration,
                category_id, tags, upload_date,
                views, likes, dislikes
            FROM videos
            ORDER BY upload_date DESC
            LIMIT {limit}
            """
            return await self.query(query)
    
    async def get_categories(self) -> ConnectorResult:
        """
        Get all video categories.
        
        Returns:
            ConnectorResult with category data
        """
        query = """
        SELECT id, name, parent_id, video_count
        FROM categories
        ORDER BY name
        """
        return await self.query(query)
    
    async def get_video_tags(
        self,
        video_id: int
    ) -> ConnectorResult:
        """
        Get tags for a specific video.
        
        Args:
            video_id: Video ID
            
        Returns:
            ConnectorResult with tag data
        """
        query = """
        SELECT t.id, t.name, vt.weight
        FROM video_tags vt
        JOIN tags t ON t.id = vt.tag_id
        WHERE vt.video_id = %s
        ORDER BY vt.weight DESC
        """
        return await self.query(query, (video_id,))
    
    async def search_videos(
        self,
        search_term: str,
        category_id: Optional[int] = None,
        limit: int = 100
    ) -> ConnectorResult:
        """
        Search videos by title/description.
        
        Args:
            search_term: Search term
            category_id: Optional category filter
            limit: Maximum results
            
        Returns:
            ConnectorResult with matching videos
        """
        conditions = ["MATCH(title, description) AGAINST(%s IN BOOLEAN MODE)"]
        params = [search_term]
        
        if category_id:
            conditions.append("category_id = %s")
            params.append(category_id)
        
        where_clause = " AND ".join(conditions)
        
        query = f"""
        SELECT 
            id, title, description, duration,
            category_id, upload_date, views,
            MATCH(title, description) AGAINST(%s IN BOOLEAN MODE) as relevance
        FROM videos
        WHERE {where_clause}
        ORDER BY relevance DESC
        LIMIT {limit}
        """
        
        params.insert(0, search_term)  # For the relevance score
        return await self.query(query, tuple(params))
    
    async def get_videos_by_category(
        self,
        category_id: int,
        order_by: str = "upload_date",
        order_dir: str = "DESC",
        limit: int = 100
    ) -> ConnectorResult:
        """
        Get videos in a category.
        
        Args:
            category_id: Category ID
            order_by: Column to order by
            order_dir: ASC or DESC
            limit: Maximum results
            
        Returns:
            ConnectorResult with videos
        """
        # Validate order_by to prevent SQL injection
        valid_columns = {"upload_date", "views", "likes", "duration", "title"}
        if order_by not in valid_columns:
            order_by = "upload_date"
        
        order_dir = "DESC" if order_dir.upper() == "DESC" else "ASC"
        
        query = f"""
        SELECT 
            id, title, description, duration,
            category_id, upload_date, views, likes
        FROM videos
        WHERE category_id = %s
        ORDER BY {order_by} {order_dir}
        LIMIT {limit}
        """
        
        return await self.query(query, (category_id,))
    
    async def get_table_schema(self, table: str) -> ConnectorResult:
        """
        Get schema information for a table.
        
        Args:
            table: Table name
            
        Returns:
            ConnectorResult with column definitions
        """
        query = """
        SELECT 
            COLUMN_NAME, DATA_TYPE, IS_NULLABLE,
            COLUMN_KEY, COLUMN_DEFAULT, EXTRA
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
        ORDER BY ORDINAL_POSITION
        """
        
        return await self.query(query, (self.config.database, table))
    
    async def get_table_stats(self, table: str) -> ConnectorResult:
        """
        Get statistics for a table.
        
        Args:
            table: Table name
            
        Returns:
            ConnectorResult with table statistics
        """
        query = """
        SELECT 
            TABLE_ROWS,
            DATA_LENGTH,
            INDEX_LENGTH,
            AUTO_INCREMENT,
            CREATE_TIME,
            UPDATE_TIME
        FROM INFORMATION_SCHEMA.TABLES
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
        """
        
        return await self.query(query, (self.config.database, table))


# Register with the component registry
def _register():
    """Register the MySQL connector."""
    registry = get_registry()
    registry.register_connector("mysql", MySQLConnector)

_register()
