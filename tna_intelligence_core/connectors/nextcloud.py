from __future__ import annotations

"""Simple Nextcloud file fetcher built on httpx."""

from typing import Any, Dict, List, Optional

import httpx

from .base import BaseConnector


class NextcloudConnector(BaseConnector):
    """Fetch supplementary analyst artifacts without blocking the agent."""

    def __init__(self, *, base_url: str, token: str, timeout: float = 10.0) -> None:
        super().__init__(base_url=base_url)
        self._headers = {'Authorization': f'Bearer {token}'}
        self._timeout = timeout

    async def healthcheck(self) -> bool:
        """Invoke a lightweight status endpoint."""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.get(f"{self.options['base_url']}/status", headers=self._headers)
            return response.status_code == 200

    async def fetch_artifacts(self, *, video_id: str) -> List[Dict[str, Any]]:
        """Return associated analyst notes or QC reports for a video."""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.get(
                f"{self.options['base_url']}/videos/{video_id}/artifacts",
                headers=self._headers,
            )
            response.raise_for_status()
            payload = response.json()
        return payload.get('items', [])

