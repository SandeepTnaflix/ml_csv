"""
MySQL connector for TNA Intelligence Core.

Provides async access to MySQL database with connection pooling,
query optimization, and prepared statements.
"""

import asyncio
from typing import Any, Dict, List, Optional, AsyncIterator
from contextlib import asynccontextmanager
import aiomysql
from aiomysql import Pool, Connection, Cursor

from .base import BaseConnector, QueryError, ConnectionError as ConnError


class MySQLConnector(BaseConnector):
    """
    Async MySQL connector with connection pooling.
    
    Features:
    - Connection pooling
    - Prepared statements
    - Transaction support
    - Query batching
    - Automatic reconnection
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize MySQL connector.
        
        Args:
            config: Configuration dict with keys:
                - host: MySQL host
                - port: MySQL port (default 3306)
                - database: Database name
                - user: Username
                - password: Password
                - pool_size: Connection pool size
                - charset: Character set (default utf8mb4)
        """
        super().__init__(config)
        self._validate_config(['host', 'database', 'user'])
        
        self.host = config['host']
        self.port = config.get('port', 3306)
        self.database = config['database']
        self.user = config['user']
        self.password = config.get('password', '')
        self.pool_size = config.get('pool_size', 10)
        self.charset = config.get('charset', 'utf8mb4')
        self.pool_recycle = config.get('pool_recycle', 3600)
        
        self._pool: Optional[Pool] = None
    
    async def connect(self) -> None:
        """
        Establish connection pool to MySQL.
        
        Raises:
            ConnError: If connection fails
        """
        try:
            self._pool = await aiomysql.create_pool(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                db=self.database,
                charset=self.charset,
                minsize=1,
                maxsize=self.pool_size,
                autocommit=False,
                pool_recycle=self.pool_recycle,
            )
            self._connected = True
            
        except Exception as e:
            raise ConnError(f"Failed to connect to MySQL: {e}")
    
    async def disconnect(self) -> None:
        """Close connection pool."""
        if self._pool:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None
        
        self._connected = False
    
    async def execute(
        self,
        query: str,
        params: Optional[tuple] = None,
        fetch: bool = True,
        **kwargs
    ) -> Any:
        """
        Execute a query and return results.
        
        Args:
            query: SQL query string
            params: Query parameters (tuple for positional)
            fetch: Whether to fetch results (False for INSERT/UPDATE/DELETE)
            **kwargs: Additional options:
                - dict_cursor: Return results as dicts (default True)
                
        Returns:
            Query results as list of tuples or dicts
            
        Raises:
            QueryError: If query execution fails
        """
        if not self._connected or not self._pool:
            raise ConnError("Not connected to MySQL")
        
        dict_cursor = kwargs.get('dict_cursor', True)
        cursor_class = aiomysql.DictCursor if dict_cursor else aiomysql.Cursor
        
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor(cursor_class) as cursor:
                    await cursor.execute(query, params)
                    
                    if fetch:
                        result = await cursor.fetchall()
                        return result
                    else:
                        await conn.commit()
                        return cursor.rowcount
                        
        except Exception as e:
            raise QueryError(f"Query execution failed: {e}")
    
    async def execute_many(
        self,
        query: str,
        params_list: List[tuple],
        **kwargs
    ) -> int:
        """
        Execute query with multiple parameter sets (bulk insert/update).
        
        Args:
            query: SQL query string
            params_list: List of parameter tuples
            **kwargs: Additional options
            
        Returns:
            Total number of affected rows
        """
        if not self._connected or not self._pool:
            raise ConnError("Not connected to MySQL")
        
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cursor:
                    await cursor.executemany(query, params_list)
                    await conn.commit()
                    return cursor.rowcount
                    
        except Exception as e:
            raise QueryError(f"Bulk execution failed: {e}")
    
    async def fetch_one(
        self,
        query: str,
        params: Optional[tuple] = None,
        **kwargs
    ) -> Optional[Dict[str, Any]]:
        """
        Execute query and fetch single result.
        
        Args:
            query: SQL query string
            params: Query parameters
            **kwargs: Additional options
            
        Returns:
            Single result dict or None
        """
        results = await self.execute(query, params, fetch=True, **kwargs)
        return results[0] if results else None
    
    async def batch_execute(
        self,
        queries: List[str],
        params: Optional[List[tuple]] = None,
        **kwargs
    ) -> List[Any]:
        """
        Execute multiple queries in batch.
        
        Args:
            queries: List of SQL query strings
            params: List of parameter tuples (one per query)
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
    
    @asynccontextmanager
    async def transaction(self):
        """
        Context manager for database transactions.
        
        Usage:
            async with connector.transaction():
                await connector.execute("INSERT ...")
                await connector.execute("UPDATE ...")
        """
        if not self._connected or not self._pool:
            raise ConnError("Not connected to MySQL")
        
        async with self._pool.acquire() as conn:
            try:
                await conn.begin()
                yield conn
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
    
    async def health_check(self) -> bool:
        """
        Check if connection is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            await self.execute("SELECT 1", fetch=True)
            return True
        except Exception:
            return False
    
    async def get_table_info(self, table: str) -> Dict[str, Any]:
        """
        Get metadata about a table.
        
        Args:
            table: Table name
            
        Returns:
            Dictionary with table metadata
        """
        # Get column info
        columns_query = f"""
        SELECT 
            COLUMN_NAME as name,
            DATA_TYPE as type,
            IS_NULLABLE as nullable,
            COLUMN_KEY as key,
            COLUMN_DEFAULT as default_value,
            EXTRA as extra,
            COLUMN_COMMENT as comment
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
        ORDER BY ORDINAL_POSITION
        """
        
        columns = await self.execute(
            columns_query,
            (self.database, table),
            dict_cursor=True
        )
        
        # Get row count
        count_query = f"SELECT COUNT(*) as cnt FROM {table}"
        count_result = await self.fetch_one(count_query)
        row_count = count_result['cnt'] if count_result else 0
        
        # Get indexes
        index_query = f"SHOW INDEX FROM {table}"
        indexes = await self.execute(index_query, dict_cursor=True)
        
        return {
            'table': table,
            'database': self.database,
            'columns': columns,
            'indexes': indexes,
            'row_count': row_count
        }
    
    async def paginate_query(
        self,
        query: str,
        params: Optional[tuple] = None,
        page_size: int = 1000,
        **kwargs
    ) -> AsyncIterator[List[Dict[str, Any]]]:
        """
        Paginate through query results.
        
        Args:
            query: SQL query (should include ORDER BY for consistent results)
            params: Query parameters
            page_size: Number of rows per page
            **kwargs: Additional options
            
        Yields:
            Pages of results
        """
        offset = 0
        while True:
            paginated_query = f"{query} LIMIT {page_size} OFFSET {offset}"
            results = await self.execute(paginated_query, params, **kwargs)
            
            if not results:
                break
            
            yield results
            
            if len(results) < page_size:
                break
            
            offset += page_size
    
    async def insert(
        self,
        table: str,
        data: Dict[str, Any],
        **kwargs
    ) -> int:
        """
        Insert a single row.
        
        Args:
            table: Table name
            data: Dictionary of column -> value
            **kwargs: Additional options
            
        Returns:
            Last insert ID
        """
        columns = ', '.join(data.keys())
        placeholders = ', '.join(['%s'] * len(data))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        
        if not self._connected or not self._pool:
            raise ConnError("Not connected to MySQL")
        
        try:
            async with self._pool.acquire() as conn:
                async with conn.cursor() as cursor:
                    await cursor.execute(query, tuple(data.values()))
                    await conn.commit()
                    return cursor.lastrowid
        except Exception as e:
            raise QueryError(f"Insert failed: {e}")
    
    async def insert_many(
        self,
        table: str,
        data: List[Dict[str, Any]],
        **kwargs
    ) -> int:
        """
        Insert multiple rows.
        
        Args:
            table: Table name
            data: List of dictionaries (column -> value)
            **kwargs: Additional options
            
        Returns:
            Number of inserted rows
        """
        if not data:
            return 0
        
        columns = ', '.join(data[0].keys())
        placeholders = ', '.join(['%s'] * len(data[0]))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        
        params_list = [tuple(row.values()) for row in data]
        return await self.execute_many(query, params_list, **kwargs)
    
    async def update(
        self,
        table: str,
        data: Dict[str, Any],
        where: str,
        where_params: Optional[tuple] = None,
        **kwargs
    ) -> int:
        """
        Update rows in table.
        
        Args:
            table: Table name
            data: Dictionary of column -> new value
            where: WHERE clause (without WHERE keyword)
            where_params: Parameters for WHERE clause
            **kwargs: Additional options
            
        Returns:
            Number of affected rows
        """
        set_clause = ', '.join([f"{k} = %s" for k in data.keys()])
        query = f"UPDATE {table} SET {set_clause} WHERE {where}"
        
        params = tuple(data.values()) + (where_params or ())
        return await self.execute(query, params, fetch=False, **kwargs)


# Convenience functions
async def create_mysql_connector(config: Dict[str, Any]) -> MySQLConnector:
    """
    Create and connect a MySQL connector.
    
    Args:
        config: Connector configuration
        
    Returns:
        Connected MySQLConnector instance
    """
    connector = MySQLConnector(config)
    await connector.connect()
    return connector
