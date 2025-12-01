from __future__ import annotations

"""Shared connector abstractions."""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseConnector(ABC):
    """Every connector exposes async fetch helpers and a healthcheck."""

    def __init__(self, **options: Any) -> None:
        self._options = options

    @property
    def options(self) -> Dict[str, Any]:
        """Return the connector options."""
        return self._options

    @abstractmethod
    async def healthcheck(self) -> bool:
        """Return True if the backing service is reachable."""

