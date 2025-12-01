"""
MySQL connector for video metadata.
"""

from typing import Any, Dict, List, Optional
import aiomysql
from config import get_config
from .base import ConnectorInterface


class MySQLConnector(ConnectorInterface):
    """
    Async MySQL connector for video metadata.
    
    Handles efficient querying of large metadata tables.
    """
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        database: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        charset: str = "utf8mb4",
        connection_pool_size: int = 10
    ):
        """
        Initialize MySQL connector.
        
        Args:
            host: MySQL host
            port: MySQL port
            database: Database name
            username: Username
            password: Password
            charset: Character set
            connection_pool_size: Connection pool size
        """
        config = get_config()
        db_config = config.databases.get("mysql", {})
        
        self.host = host or (db_config.host if isinstance(db_config, dict) else getattr(db_config, 'host', 'localhost'))
        self.port = port or (db_config.port if isinstance(db_config, dict) else getattr(db_config, 'port', 3306))
        self.database = database or (db_config.database if isinstance(db_config, dict) else getattr(db_config, 'database', 'tnaflix'))
        self.username = username or (db_config.username if isinstance(db_config, dict) else getattr(db_config, 'username', 'root'))
        self.password = password or (db_config.password if isinstance(db_config, dict) else getattr(db_config, 'password', ''))
        self.charset = charset or (db_config.charset if isinstance(db_config, dict) else getattr(db_config, 'charset', 'utf8mb4'))
        self.connection_pool_size = connection_pool_size
        
        self._pool: Optional[aiomysql.Pool] = None
        self._connected = False
    
    async def connect(self) -> None:
        """
        Establish connection pool to MySQL.
        
        Raises:
            ConnectionError: If connection fails
        """
        try:
            self._pool = await aiomysql.create_pool(
                host=self.host,
                port=self.port,
                user=self.username,
                password=self.password,
                db=self.database,
                charset=self.charset,
                minsize=1,
                maxsize=self.connection_pool_size,
                autocommit=True
            )
            self._connected = True
        except Exception as e:
            self._connected = False
            raise ConnectionError(f"Failed to connect to MySQL: {e}")
    
    async def disconnect(self) -> None:
        """Close MySQL connection pool."""
        if self._pool:
            self._pool.close()
            await self._pool.wait_closed()
        self._connected = False
    
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute a query and return results.
        
        Args:
            query: SQL query string (supports parameterized queries)
            parameters: Optional query parameters
            
        Returns:
            List of result dictionaries
        """
        if not self._connected or not self._pool:
            await self.connect()
        
        async with self._pool.acquire() as conn:
            async with conn.cursor(aiomysql.DictCursor) as cursor:
                if parameters:
                    await cursor.execute(query, parameters)
                else:
                    await cursor.execute(query)
                
                results = await cursor.fetchall()
                return list(results)
    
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
        if not self._connected or not self._pool:
            await self.connect()
        
        total_affected = 0
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cursor:
                for params in parameters_list:
                    await cursor.execute(query, params)
                    total_affected += cursor.rowcount
                await conn.commit()
        
        return total_affected
    
    def is_connected(self) -> bool:
        """
        Check if connection is active.
        
        Returns:
            True if connected, False otherwise
        """
        return self._connected and self._pool is not None
    
    async def get_video_metadata(
        self,
        video_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a specific video.
        
        Args:
            video_id: Video ID
            
        Returns:
            Video metadata dictionary or None if not found
        """
        query = """
        SELECT 
            video_id,
            title,
            description,
            duration,
            upload_date,
            category,
            tags,
            view_count,
            like_count,
            creator_id
        FROM videos
        WHERE video_id = %(video_id)s
        LIMIT 1
        """
        
        results = await self.execute_query(query, {"video_id": video_id})
        return results[0] if results else None
    
    async def get_videos_by_category(
        self,
        category: str,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get videos by category.
        
        Args:
            category: Category name
            limit: Maximum number of results
            
        Returns:
            List of video metadata dictionaries
        """
        query = """
        SELECT 
            video_id,
            title,
            description,
            category,
            view_count
        FROM videos
        WHERE category = %(category)s
        ORDER BY view_count DESC
        LIMIT %(limit)s
        """
        
        return await self.execute_query(query, {"category": category, "limit": limit})
    
    async def search_videos(
        self,
        search_term: str,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Search videos by title or description.
        
        Args:
            search_term: Search term
            limit: Maximum number of results
            
        Returns:
            List of matching video metadata dictionaries
        """
        query = """
        SELECT 
            video_id,
            title,
            description,
            category,
            view_count
        FROM videos
        WHERE 
            title LIKE %(search_term)s 
            OR description LIKE %(search_term)s
        ORDER BY view_count DESC
        LIMIT %(limit)s
        """
        
        search_pattern = f"%{search_term}%"
        return await self.execute_query(
            query,
            {"search_term": search_pattern, "limit": limit}
        )
