from __future__ import annotations

"""Async ClickHouse connector built on clickhouse-connect."""

import asyncio
from typing import Any, Dict, List, Optional

from .base import BaseConnector

try:
    import clickhouse_connect  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    clickhouse_connect = None  # type: ignore


class ClickHouseConnector(BaseConnector):
    """Wrapper around the ClickHouse Python client with async helpers."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 8443,
        user: str,
        password: str,
        secure: bool = True,
        client: Any | None = None,
    ) -> None:
        super().__init__(host=host, port=port, user=user, secure=secure)
        self._password = password
        self._client = client or self._build_client()

    def _build_client(self) -> Any | None:
        """Build a ClickHouse client if the dependency is installed."""
        if clickhouse_connect is None:
            return None
        return clickhouse_connect.get_client(
            host=self.options['host'],
            port=self.options['port'],
            username=self.options['user'],
            password=self._password,
            secure=self.options['secure'],
        )

    async def healthcheck(self) -> bool:
        """Ping the ClickHouse server."""
        if not self._client:
            return False
        return (await asyncio.to_thread(self._client.command, 'SELECT 1')) is not None

    async def fetch_view_patterns(self, *, identifier: str | None, limit: int = 1000) -> List[Dict[str, Any]]:
        """Return aggregate view metrics for a video or dataset."""
        if not self._client:
            # Fallback mock for environments without ClickHouse installed
            return [
                {
                    'identifier': identifier or 'unknown',
                    'metric': 'view_share',
                    'value': 0.42,
                    'window': '7d',
                }
            ]
        query = (
            'SELECT video_id, heatmap, watch_time, geo_bucket '
            'FROM view_patterns '
            'WHERE video_id = %(identifier)s '
            'LIMIT %(limit)s'
        )
        params = {'identifier': identifier, 'limit': limit}
        rows = await asyncio.to_thread(self._client.query, query, parameters=params)
        return rows.result_rows  # type: ignore[return-value]

