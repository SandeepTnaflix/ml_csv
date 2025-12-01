from __future__ import annotations

"""Async MySQL connector built on aiomysql."""

from typing import Any, Dict, Optional

from .base import BaseConnector

try:
    import aiomysql  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    aiomysql = None  # type: ignore


class MySQLConnector(BaseConnector):
    """Provide async access to MySQL metadata tables."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        pool_size: int = 10,
    ) -> None:
        super().__init__(host=host, port=port, user=user, database=database)
        self._password = password
        self._pool_size = pool_size
        self._pool: Any = None

    async def _ensure_pool(self) -> Any:
        """Create a connection pool if one does not already exist."""
        if self._pool:
            return self._pool
        if aiomysql is None:
            raise RuntimeError('aiomysql is required for the MySQLConnector')
        self._pool = await aiomysql.create_pool(  # type: ignore[call-arg]
            host=self.options['host'],
            port=self.options['port'],
            user=self.options['user'],
            password=self._password,
            db=self.options['database'],
            minsize=1,
            maxsize=self._pool_size,
            autocommit=True,
        )
        return self._pool

    async def healthcheck(self) -> bool:
        """Verify that MySQL is reachable."""
        pool = await self._ensure_pool()
        async with pool.acquire() as connection:  # type: ignore[attr-defined]
            async with connection.cursor() as cursor:
                await cursor.execute('SELECT 1')
                await cursor.fetchall()
        return True

    async def fetch_video_metadata(self, *, video_id: str) -> Dict[str, Any]:
        """Return metadata for a single video row."""
        pool = await self._ensure_pool()
        query = (
            'SELECT video_id, title, duration, categories, tags, release_date '
            'FROM videos WHERE video_id = %s'
        )
        async with pool.acquire() as connection:  # type: ignore[attr-defined]
            async with connection.cursor(aiomysql.DictCursor) as cursor:  # type: ignore[attr-defined]
                await cursor.execute(query, (video_id,))
                row = await cursor.fetchone()
        return row or {}

    async def fetch_dataset_record(self, *, dataset_name: str) -> Dict[str, Any]:
        """Return metadata for a logical dataset (e.g., heatmaps)."""
        pool = await self._ensure_pool()
        query = 'SELECT name, description, owner, freshness_hours FROM datasets WHERE name = %s'
        async with pool.acquire() as connection:  # type: ignore[attr-defined]
            async with connection.cursor(aiomysql.DictCursor) as cursor:  # type: ignore[attr-defined]
                await cursor.execute(query, (dataset_name,))
                row = await cursor.fetchone()
        return row or {}

