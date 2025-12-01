"""
ClickHouse Connector
====================

Async-compatible connector for ClickHouse analytics database.

Features:
- HTTP and native protocol support
- Connection pooling
- Query caching
- Batch operations
- NumPy/Pandas integration

Usage:
    from connectors.clickhouse import ClickHouseConnector
    from core.config import get_config
    
    config = get_config()
    connector = ClickHouseConnector(config.connectors.clickhouse)
    
    async with connector:
        result = await connector.query("SELECT count() FROM videos")
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
import json

from connectors.base import (
    BaseConnector, 
    ConnectorResult, 
    ConnectorStatus, 
    QueryOptions
)
from core.config import ClickHouseConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class ClickHouseConnector(BaseConnector[ClickHouseConfig]):
    """
    ClickHouse database connector.
    
    Optimized for large-scale analytics queries with:
    - Connection pooling
    - Query result caching
    - Batch processing
    - Streaming for large result sets
    """
    
    def __init__(self, config: ClickHouseConfig):
        """
        Initialize the ClickHouse connector.
        
        Args:
            config: ClickHouse configuration
        """
        super().__init__(config)
        self._client = None
        self._pool = None
    
    async def connect(self) -> bool:
        """
        Establish connection to ClickHouse.
        
        Uses clickhouse-connect for HTTP protocol connection.
        
        Returns:
            True if connection successful
        """
        self._set_status(ConnectorStatus.CONNECTING)
        
        try:
            # Import here to allow lazy loading
            import clickhouse_connect
            
            self._client = clickhouse_connect.get_client(
                host=self.config.host,
                port=self.config.port,
                database=self.config.database,
                username=self.config.user,
                password=self.config.password,
                secure=self.config.secure,
                connect_timeout=self.config.timeout,
            )
            
            # Verify connection
            self._client.ping()
            
            self._set_status(ConnectorStatus.CONNECTED)
            logger.info(
                f"Connected to ClickHouse at {self.config.host}:{self.config.port}"
            )
            return True
            
        except ImportError:
            error = "clickhouse-connect package not installed"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to connect to ClickHouse: {e}"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ConnectionError(error)
    
    async def disconnect(self) -> None:
        """Close the ClickHouse connection."""
        if self._client:
            try:
                self._client.close()
            except Exception as e:
                logger.warning(f"Error closing ClickHouse connection: {e}")
            finally:
                self._client = None
                self._set_status(ConnectorStatus.DISCONNECTED)
                logger.info("Disconnected from ClickHouse")
    
    async def health_check(self) -> bool:
        """
        Check ClickHouse connection health.
        
        Returns:
            True if connection is healthy
        """
        if not self._client:
            return False
            
        try:
            self._client.ping()
            return True
        except Exception as e:
            logger.warning(f"ClickHouse health check failed: {e}")
            return False
    
    async def query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        options: Optional[QueryOptions] = None
    ) -> ConnectorResult:
        """
        Execute a query against ClickHouse.
        
        Args:
            query: SQL query string
            params: Query parameters
            options: Query execution options
            
        Returns:
            ConnectorResult with query results
        """
        await self.ensure_connected()
        options = options or QueryOptions()
        
        start_time = datetime.now()
        
        try:
            # Apply max rows limit if specified
            if options.max_rows:
                if "LIMIT" not in query.upper():
                    query = f"{query} LIMIT {options.max_rows}"
            
            # Execute query
            # Run in executor since clickhouse-connect is synchronous
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self._execute_query(query, params)
            )
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data=result["data"],
                row_count=result["row_count"],
                execution_time_ms=execution_time,
                metadata={
                    "columns": result.get("columns", []),
                    "query": query
                }
            )
            
        except Exception as e:
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            logger.error(f"ClickHouse query failed: {e}")
            return ConnectorResult.error_result(
                error=str(e),
                query=query
            )
    
    def _execute_query(
        self, 
        query: str, 
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synchronous query execution (runs in executor).
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            Dictionary with data, row_count, and columns
        """
        if params:
            result = self._client.query(query, parameters=params)
        else:
            result = self._client.query(query)
        
        return {
            "data": result.result_rows,
            "row_count": result.row_count,
            "columns": result.column_names
        }
    
    async def query_df(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None
    ) -> "pd.DataFrame":
        """
        Execute query and return as pandas DataFrame.
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            pandas DataFrame with results
        """
        await self.ensure_connected()
        
        try:
            import pandas as pd
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self._client.query_df(query, parameters=params)
            )
            return result
            
        except ImportError:
            raise ImportError("pandas is required for query_df")
    
    async def query_np(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, List[str]]:
        """
        Execute query and return as NumPy arrays.
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            Tuple of (numpy array, column names)
        """
        await self.ensure_connected()
        
        try:
            import numpy as np
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self._client.query_np(query, parameters=params)
            )
            return result
            
        except ImportError:
            raise ImportError("numpy is required for query_np")
    
    # ========================================================================
    # Domain-Specific Methods
    # ========================================================================
    
    async def get_view_patterns(
        self,
        video_id: Optional[int] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 1000
    ) -> ConnectorResult:
        """
        Get view patterns for videos.
        
        Args:
            video_id: Optional specific video ID
            date_from: Start date (YYYY-MM-DD)
            date_to: End date (YYYY-MM-DD)
            limit: Maximum rows to return
            
        Returns:
            ConnectorResult with view pattern data
        """
        conditions = []
        params = {}
        
        if video_id:
            conditions.append("video_id = {video_id:Int64}")
            params["video_id"] = video_id
        
        if date_from:
            conditions.append("date >= {date_from:Date}")
            params["date_from"] = date_from
        
        if date_to:
            conditions.append("date <= {date_to:Date}")
            params["date_to"] = date_to
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            video_id,
            date,
            hour,
            view_count,
            unique_viewers,
            avg_watch_duration,
            completion_rate
        FROM view_patterns
        WHERE {where_clause}
        ORDER BY date DESC, hour DESC
        LIMIT {limit}
        """
        
        return await self.query(query, params)
    
    async def get_heatmap_data(
        self,
        video_id: int,
        granularity: str = "1s"
    ) -> ConnectorResult:
        """
        Get heatmap data for a specific video.
        
        Args:
            video_id: Video ID
            granularity: Time granularity (1s, 5s, 10s)
            
        Returns:
            ConnectorResult with heatmap data
        """
        query = """
        SELECT 
            position_seconds,
            view_count,
            rewatch_count,
            skip_count,
            engagement_score
        FROM video_heatmaps
        WHERE video_id = {video_id:Int64}
        ORDER BY position_seconds
        """
        
        return await self.query(query, {"video_id": video_id})
    
    async def get_aggregated_stats(
        self,
        group_by: str = "category",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None
    ) -> ConnectorResult:
        """
        Get aggregated statistics grouped by a dimension.
        
        Args:
            group_by: Dimension to group by (category, date, hour)
            date_from: Start date
            date_to: End date
            
        Returns:
            ConnectorResult with aggregated stats
        """
        conditions = []
        params = {}
        
        if date_from:
            conditions.append("date >= {date_from:Date}")
            params["date_from"] = date_from
        
        if date_to:
            conditions.append("date <= {date_to:Date}")
            params["date_to"] = date_to
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        query = f"""
        SELECT 
            {group_by},
            count() as video_count,
            sum(view_count) as total_views,
            avg(avg_watch_duration) as avg_duration,
            avg(completion_rate) as avg_completion
        FROM view_patterns
        WHERE {where_clause}
        GROUP BY {group_by}
        ORDER BY total_views DESC
        LIMIT 100
        """
        
        return await self.query(query, params)
    
    async def get_table_sample(
        self,
        table: str,
        sample_size: int = 100
    ) -> ConnectorResult:
        """
        Get a sample of rows from a table.
        
        Args:
            table: Table name
            sample_size: Number of rows to sample
            
        Returns:
            ConnectorResult with sample data
        """
        # Use SAMPLE for large tables
        query = f"""
        SELECT *
        FROM {table}
        LIMIT {sample_size}
        """
        
        return await self.query(query)
    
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
            name,
            type,
            default_kind,
            default_expression,
            comment
        FROM system.columns
        WHERE table = {table:String}
        AND database = {database:String}
        """
        
        return await self.query(query, {
            "table": table,
            "database": self.config.database
        })
    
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
            total_rows,
            total_bytes,
            formatReadableSize(total_bytes) as size_readable,
            engine,
            partition_key,
            sorting_key
        FROM system.tables
        WHERE name = {table:String}
        AND database = {database:String}
        """
        
        return await self.query(query, {
            "table": table,
            "database": self.config.database
        })


# Register with the component registry
def _register():
    """Register the ClickHouse connector."""
    registry = get_registry()
    registry.register_connector("clickhouse", ClickHouseConnector)

_register()
