"""
TNA Intelligence Core - Data Connectors
========================================

Provides modular, swappable connectors for various data sources:
- ClickHouse: Analytics and view patterns
- MySQL: Video metadata
- Nextcloud: File storage
- GitHub: Repository access
"""

from connectors.base import BaseConnector, ConnectorResult
from connectors.clickhouse import ClickHouseConnector
from connectors.mysql import MySQLConnector
from connectors.nextcloud import NextcloudConnector
from connectors.github import GitHubConnector

__all__ = [
    "BaseConnector",
    "ConnectorResult",
    "ClickHouseConnector",
    "MySQLConnector",
    "NextcloudConnector",
    "GitHubConnector",
]
