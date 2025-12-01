"""
Nextcloud Connector
===================

WebDAV-based connector for Nextcloud file storage.

Features:
- File upload/download
- Directory listing
- File metadata access
- Async file operations

Usage:
    from connectors.nextcloud import NextcloudConnector
    from core.config import get_config
    
    config = get_config()
    connector = NextcloudConnector(config.connectors.nextcloud)
    
    async with connector:
        files = await connector.list_files("/datasets")
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
from pathlib import Path
import io

from connectors.base import (
    BaseConnector,
    ConnectorResult,
    ConnectorStatus,
    QueryOptions
)
from core.config import NextcloudConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class NextcloudConnector(BaseConnector[NextcloudConfig]):
    """
    Nextcloud file storage connector.
    
    Provides access to files stored in Nextcloud via WebDAV.
    """
    
    def __init__(self, config: NextcloudConfig):
        """
        Initialize the Nextcloud connector.
        
        Args:
            config: Nextcloud configuration
        """
        super().__init__(config)
        self._client = None
    
    async def connect(self) -> bool:
        """
        Establish connection to Nextcloud.
        
        Returns:
            True if connection successful
        """
        self._set_status(ConnectorStatus.CONNECTING)
        
        try:
            from webdav3.client import Client
            
            options = {
                'webdav_hostname': f"{self.config.url}/remote.php/dav/files/{self.config.username}",
                'webdav_login': self.config.username,
                'webdav_password': self.config.password,
            }
            
            self._client = Client(options)
            
            # Verify connection by checking root
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._client.check)
            
            self._set_status(ConnectorStatus.CONNECTED)
            logger.info(f"Connected to Nextcloud at {self.config.url}")
            return True
            
        except ImportError:
            error = "webdavclient3 package not installed"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to connect to Nextcloud: {e}"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ConnectionError(error)
    
    async def disconnect(self) -> None:
        """Close the Nextcloud connection."""
        self._client = None
        self._set_status(ConnectorStatus.DISCONNECTED)
        logger.info("Disconnected from Nextcloud")
    
    async def health_check(self) -> bool:
        """
        Check Nextcloud connection health.
        
        Returns:
            True if connection is healthy
        """
        if not self._client:
            return False
            
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._client.check)
            return True
        except Exception as e:
            logger.warning(f"Nextcloud health check failed: {e}")
            return False
    
    async def query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        options: Optional[QueryOptions] = None
    ) -> ConnectorResult:
        """
        Execute a file operation query.
        
        For Nextcloud, the query is a path for listing.
        
        Args:
            query: Path to list or file operation
            params: Operation parameters
            options: Query options
            
        Returns:
            ConnectorResult with file listing
        """
        return await self.list_files(query)
    
    async def list_files(
        self,
        path: str = "/",
        recursive: bool = False
    ) -> ConnectorResult:
        """
        List files in a directory.
        
        Args:
            path: Directory path
            recursive: Whether to list recursively
            
        Returns:
            ConnectorResult with file listing
        """
        await self.ensure_connected()
        
        start_time = datetime.now()
        full_path = self._get_full_path(path)
        
        try:
            loop = asyncio.get_event_loop()
            
            if recursive:
                files = await loop.run_in_executor(
                    None,
                    lambda: self._list_recursive(full_path)
                )
            else:
                files = await loop.run_in_executor(
                    None,
                    lambda: self._client.list(full_path)
                )
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data=files,
                row_count=len(files),
                execution_time_ms=execution_time,
                metadata={"path": path}
            )
            
        except Exception as e:
            logger.error(f"Failed to list files: {e}")
            return ConnectorResult.error_result(str(e))
    
    def _list_recursive(self, path: str) -> List[str]:
        """Recursively list all files."""
        all_files = []
        items = self._client.list(path)
        
        for item in items:
            full_path = f"{path}/{item}".replace("//", "/")
            all_files.append(full_path)
            
            # If it's a directory, recurse
            if item.endswith("/"):
                all_files.extend(self._list_recursive(full_path))
        
        return all_files
    
    async def download_file(
        self,
        remote_path: str,
        local_path: Optional[str] = None
    ) -> ConnectorResult:
        """
        Download a file from Nextcloud.
        
        Args:
            remote_path: Path in Nextcloud
            local_path: Local path to save (optional, returns bytes if None)
            
        Returns:
            ConnectorResult with file content or success status
        """
        await self.ensure_connected()
        
        start_time = datetime.now()
        full_path = self._get_full_path(remote_path)
        
        try:
            loop = asyncio.get_event_loop()
            
            if local_path:
                # Download to file
                await loop.run_in_executor(
                    None,
                    lambda: self._client.download_sync(full_path, local_path)
                )
                data = {"saved_to": local_path}
            else:
                # Download to memory
                buffer = io.BytesIO()
                await loop.run_in_executor(
                    None,
                    lambda: self._client.download_from(buffer, full_path)
                )
                data = buffer.getvalue()
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data=data,
                execution_time_ms=execution_time,
                metadata={"remote_path": remote_path}
            )
            
        except Exception as e:
            logger.error(f"Failed to download file: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def upload_file(
        self,
        local_path: str,
        remote_path: str
    ) -> ConnectorResult:
        """
        Upload a file to Nextcloud.
        
        Args:
            local_path: Local file path
            remote_path: Destination path in Nextcloud
            
        Returns:
            ConnectorResult with upload status
        """
        await self.ensure_connected()
        
        start_time = datetime.now()
        full_path = self._get_full_path(remote_path)
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._client.upload_sync(local_path, full_path)
            )
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data={"uploaded": True, "path": remote_path},
                execution_time_ms=execution_time
            )
            
        except Exception as e:
            logger.error(f"Failed to upload file: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def get_file_info(self, path: str) -> ConnectorResult:
        """
        Get file metadata.
        
        Args:
            path: File path
            
        Returns:
            ConnectorResult with file info
        """
        await self.ensure_connected()
        
        full_path = self._get_full_path(path)
        
        try:
            loop = asyncio.get_event_loop()
            info = await loop.run_in_executor(
                None,
                lambda: self._client.info(full_path)
            )
            
            return ConnectorResult.success_result(
                data=info,
                metadata={"path": path}
            )
            
        except Exception as e:
            logger.error(f"Failed to get file info: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def mkdir(self, path: str) -> ConnectorResult:
        """
        Create a directory.
        
        Args:
            path: Directory path to create
            
        Returns:
            ConnectorResult with status
        """
        await self.ensure_connected()
        
        full_path = self._get_full_path(path)
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._client.mkdir(full_path)
            )
            
            return ConnectorResult.success_result(
                data={"created": True, "path": path}
            )
            
        except Exception as e:
            logger.error(f"Failed to create directory: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def delete(self, path: str) -> ConnectorResult:
        """
        Delete a file or directory.
        
        Args:
            path: Path to delete
            
        Returns:
            ConnectorResult with status
        """
        await self.ensure_connected()
        
        full_path = self._get_full_path(path)
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._client.clean(full_path)
            )
            
            return ConnectorResult.success_result(
                data={"deleted": True, "path": path}
            )
            
        except Exception as e:
            logger.error(f"Failed to delete: {e}")
            return ConnectorResult.error_result(str(e))
    
    def _get_full_path(self, path: str) -> str:
        """Combine root path with given path."""
        root = self.config.root_path.rstrip("/")
        path = path.lstrip("/")
        return f"{root}/{path}" if path else root


# Register with the component registry
def _register():
    """Register the Nextcloud connector."""
    registry = get_registry()
    registry.register_connector("nextcloud", NextcloudConnector)

_register()
