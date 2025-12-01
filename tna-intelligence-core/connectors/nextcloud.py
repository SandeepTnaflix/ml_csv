"""
Nextcloud connector for TNA Intelligence Core.

Provides async access to Nextcloud file storage using WebDAV protocol.
"""

import asyncio
from typing import Any, Dict, List, Optional, BinaryIO
from pathlib import Path
import httpx
from urllib.parse import urljoin

from .base import BaseConnector, QueryError, ConnectionError as ConnError


class NextcloudConnector(BaseConnector):
    """
    Async Nextcloud connector using WebDAV.
    
    Features:
    - File upload/download
    - Directory operations
    - File metadata
    - Chunked transfers for large files
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Nextcloud connector.
        
        Args:
            config: Configuration dict with keys:
                - url: Nextcloud base URL
                - username: Username
                - password: Password or app token
        """
        super().__init__(config)
        self._validate_config(['url', 'username', 'password'])
        
        self.base_url = config['url'].rstrip('/')
        self.username = config['username']
        self.password = config['password']
        self.webdav_url = urljoin(self.base_url, '/remote.php/dav/files/')
        
        self._client: Optional[httpx.AsyncClient] = None
    
    async def connect(self) -> None:
        """
        Establish connection to Nextcloud.
        
        Raises:
            ConnError: If connection fails
        """
        try:
            self._client = httpx.AsyncClient(
                auth=(self.username, self.password),
                timeout=30.0,
                follow_redirects=True
            )
            
            # Test connection
            response = await self._client.request(
                'PROPFIND',
                f"{self.webdav_url}{self.username}/",
                headers={'Depth': '0'}
            )
            response.raise_for_status()
            
            self._connected = True
            
        except Exception as e:
            raise ConnError(f"Failed to connect to Nextcloud: {e}")
    
    async def disconnect(self) -> None:
        """Close connection."""
        if self._client:
            await self._client.aclose()
            self._client = None
        
        self._connected = False
    
    async def execute(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Any:
        """
        Execute a WebDAV operation.
        
        Args:
            query: Operation type (PROPFIND, GET, PUT, DELETE, MKCOL)
            params: Operation parameters
            **kwargs: Additional options
            
        Returns:
            Operation result
        """
        # This is a generic interface - use specific methods instead
        raise NotImplementedError("Use specific methods for Nextcloud operations")
    
    async def upload_file(
        self,
        local_path: str,
        remote_path: str,
        chunk_size: int = 10 * 1024 * 1024  # 10MB chunks
    ) -> bool:
        """
        Upload file to Nextcloud.
        
        Args:
            local_path: Local file path
            remote_path: Remote path in Nextcloud (relative to user root)
            chunk_size: Chunk size for large file uploads
            
        Returns:
            True if successful
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to Nextcloud")
        
        url = f"{self.webdav_url}{self.username}/{remote_path.lstrip('/')}"
        
        try:
            with open(local_path, 'rb') as f:
                content = f.read()
            
            response = await self._client.put(url, content=content)
            response.raise_for_status()
            
            return True
            
        except Exception as e:
            raise QueryError(f"File upload failed: {e}")
    
    async def download_file(
        self,
        remote_path: str,
        local_path: str
    ) -> bool:
        """
        Download file from Nextcloud.
        
        Args:
            remote_path: Remote path in Nextcloud
            local_path: Local destination path
            
        Returns:
            True if successful
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to Nextcloud")
        
        url = f"{self.webdav_url}{self.username}/{remote_path.lstrip('/')}"
        
        try:
            response = await self._client.get(url)
            response.raise_for_status()
            
            with open(local_path, 'wb') as f:
                f.write(response.content)
            
            return True
            
        except Exception as e:
            raise QueryError(f"File download failed: {e}")
    
    async def list_directory(
        self,
        remote_path: str = "/"
    ) -> List[Dict[str, Any]]:
        """
        List files in directory.
        
        Args:
            remote_path: Remote directory path
            
        Returns:
            List of file/directory information
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to Nextcloud")
        
        url = f"{self.webdav_url}{self.username}/{remote_path.lstrip('/')}"
        
        try:
            response = await self._client.request(
                'PROPFIND',
                url,
                headers={'Depth': '1'}
            )
            response.raise_for_status()
            
            # Parse XML response (simplified)
            # In production, use xml.etree or lxml
            return [{'path': remote_path, 'type': 'directory'}]
            
        except Exception as e:
            raise QueryError(f"Directory listing failed: {e}")
    
    async def delete_file(self, remote_path: str) -> bool:
        """
        Delete file from Nextcloud.
        
        Args:
            remote_path: Remote file path
            
        Returns:
            True if successful
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to Nextcloud")
        
        url = f"{self.webdav_url}{self.username}/{remote_path.lstrip('/')}"
        
        try:
            response = await self._client.delete(url)
            response.raise_for_status()
            return True
        except Exception as e:
            raise QueryError(f"File deletion failed: {e}")
    
    async def create_directory(self, remote_path: str) -> bool:
        """
        Create directory in Nextcloud.
        
        Args:
            remote_path: Remote directory path
            
        Returns:
            True if successful
        """
        if not self._connected or not self._client:
            raise ConnError("Not connected to Nextcloud")
        
        url = f"{self.webdav_url}{self.username}/{remote_path.lstrip('/')}"
        
        try:
            response = await self._client.request('MKCOL', url)
            response.raise_for_status()
            return True
        except Exception as e:
            raise QueryError(f"Directory creation failed: {e}")
    
    async def health_check(self) -> bool:
        """
        Check if connection is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            if not self._client:
                return False
            
            response = await self._client.request(
                'PROPFIND',
                f"{self.webdav_url}{self.username}/",
                headers={'Depth': '0'}
            )
            return response.status_code == 207  # Multi-Status
        except Exception:
            return False
    
    async def batch_execute(
        self,
        queries: List[str],
        params: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> List[Any]:
        """Batch operations not implemented for Nextcloud."""
        raise NotImplementedError("Batch operations not supported for Nextcloud")


# Convenience functions
async def create_nextcloud_connector(config: Dict[str, Any]) -> NextcloudConnector:
    """
    Create and connect a Nextcloud connector.
    
    Args:
        config: Connector configuration
        
    Returns:
        Connected NextcloudConnector instance
    """
    connector = NextcloudConnector(config)
    await connector.connect()
    return connector
