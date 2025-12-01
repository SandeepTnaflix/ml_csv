"""
GitHub Connector
================

Connector for accessing GitHub repositories and files.

Features:
- Repository file access
- File content retrieval
- Repository metadata
- Async operations

Usage:
    from connectors.github import GitHubConnector
    from core.config import get_config
    
    config = get_config()
    connector = GitHubConnector(config.connectors.github)
    
    async with connector:
        files = await connector.list_files("datasets/")
"""

import asyncio
import base64
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime

from connectors.base import (
    BaseConnector,
    ConnectorResult,
    ConnectorStatus,
    QueryOptions
)
from core.config import GitHubConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class GitHubConnector(BaseConnector[GitHubConfig]):
    """
    GitHub repository connector.
    
    Provides access to files stored in GitHub repositories.
    """
    
    def __init__(self, config: GitHubConfig):
        """
        Initialize the GitHub connector.
        
        Args:
            config: GitHub configuration
        """
        super().__init__(config)
        self._github = None
        self._repo = None
    
    async def connect(self) -> bool:
        """
        Establish connection to GitHub.
        
        Returns:
            True if connection successful
        """
        self._set_status(ConnectorStatus.CONNECTING)
        
        try:
            from github import Github
            
            # Create GitHub client
            loop = asyncio.get_event_loop()
            
            def init_client():
                g = Github(self.config.token)
                repo = g.get_repo(f"{self.config.org}/{self.config.repo}")
                return g, repo
            
            self._github, self._repo = await loop.run_in_executor(
                None, init_client
            )
            
            self._set_status(ConnectorStatus.CONNECTED)
            logger.info(
                f"Connected to GitHub repo {self.config.org}/{self.config.repo}"
            )
            return True
            
        except ImportError:
            error = "PyGithub package not installed"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to connect to GitHub: {e}"
            self._set_status(ConnectorStatus.ERROR, error)
            logger.error(error)
            raise ConnectionError(error)
    
    async def disconnect(self) -> None:
        """Close the GitHub connection."""
        self._github = None
        self._repo = None
        self._set_status(ConnectorStatus.DISCONNECTED)
        logger.info("Disconnected from GitHub")
    
    async def health_check(self) -> bool:
        """
        Check GitHub connection health.
        
        Returns:
            True if connection is healthy
        """
        if not self._github or not self._repo:
            return False
            
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._repo.get_branches()
            )
            return True
        except Exception as e:
            logger.warning(f"GitHub health check failed: {e}")
            return False
    
    async def query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        options: Optional[QueryOptions] = None
    ) -> ConnectorResult:
        """
        Execute a file operation query.
        
        For GitHub, the query is a path for listing.
        
        Args:
            query: Path to list
            params: Operation parameters
            options: Query options
            
        Returns:
            ConnectorResult with file listing
        """
        return await self.list_files(query)
    
    async def list_files(
        self,
        path: str = "",
        branch: str = "main"
    ) -> ConnectorResult:
        """
        List files in a repository path.
        
        Args:
            path: Directory path in repository
            branch: Branch name
            
        Returns:
            ConnectorResult with file listing
        """
        await self.ensure_connected()
        
        start_time = datetime.now()
        
        try:
            loop = asyncio.get_event_loop()
            contents = await loop.run_in_executor(
                None,
                lambda: self._repo.get_contents(path, ref=branch)
            )
            
            # Handle single file vs directory
            if not isinstance(contents, list):
                contents = [contents]
            
            files = [
                {
                    "name": c.name,
                    "path": c.path,
                    "type": c.type,  # "file" or "dir"
                    "size": c.size if c.type == "file" else None,
                    "sha": c.sha
                }
                for c in contents
            ]
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data=files,
                row_count=len(files),
                execution_time_ms=execution_time,
                metadata={"path": path, "branch": branch}
            )
            
        except Exception as e:
            logger.error(f"Failed to list files: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def get_file_content(
        self,
        path: str,
        branch: str = "main",
        decode: bool = True
    ) -> ConnectorResult:
        """
        Get content of a file.
        
        Args:
            path: File path in repository
            branch: Branch name
            decode: Whether to decode from base64
            
        Returns:
            ConnectorResult with file content
        """
        await self.ensure_connected()
        
        start_time = datetime.now()
        
        try:
            loop = asyncio.get_event_loop()
            file_content = await loop.run_in_executor(
                None,
                lambda: self._repo.get_contents(path, ref=branch)
            )
            
            if decode:
                content = base64.b64decode(file_content.content).decode('utf-8')
            else:
                content = file_content.content
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return ConnectorResult.success_result(
                data=content,
                execution_time_ms=execution_time,
                metadata={
                    "path": path,
                    "sha": file_content.sha,
                    "size": file_content.size
                }
            )
            
        except Exception as e:
            logger.error(f"Failed to get file content: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def get_file_raw(
        self,
        path: str,
        branch: str = "main"
    ) -> ConnectorResult:
        """
        Get raw bytes of a file.
        
        Args:
            path: File path in repository
            branch: Branch name
            
        Returns:
            ConnectorResult with file bytes
        """
        await self.ensure_connected()
        
        try:
            loop = asyncio.get_event_loop()
            file_content = await loop.run_in_executor(
                None,
                lambda: self._repo.get_contents(path, ref=branch)
            )
            
            content = base64.b64decode(file_content.content)
            
            return ConnectorResult.success_result(
                data=content,
                metadata={"path": path, "size": len(content)}
            )
            
        except Exception as e:
            logger.error(f"Failed to get file raw: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def get_repo_info(self) -> ConnectorResult:
        """
        Get repository information.
        
        Returns:
            ConnectorResult with repo metadata
        """
        await self.ensure_connected()
        
        try:
            loop = asyncio.get_event_loop()
            
            def get_info():
                return {
                    "name": self._repo.name,
                    "full_name": self._repo.full_name,
                    "description": self._repo.description,
                    "default_branch": self._repo.default_branch,
                    "size": self._repo.size,
                    "language": self._repo.language,
                    "created_at": self._repo.created_at.isoformat(),
                    "updated_at": self._repo.updated_at.isoformat(),
                }
            
            info = await loop.run_in_executor(None, get_info)
            
            return ConnectorResult.success_result(data=info)
            
        except Exception as e:
            logger.error(f"Failed to get repo info: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def list_branches(self) -> ConnectorResult:
        """
        List repository branches.
        
        Returns:
            ConnectorResult with branch list
        """
        await self.ensure_connected()
        
        try:
            loop = asyncio.get_event_loop()
            branches = await loop.run_in_executor(
                None,
                lambda: list(self._repo.get_branches())
            )
            
            branch_list = [
                {
                    "name": b.name,
                    "sha": b.commit.sha,
                    "protected": b.protected
                }
                for b in branches
            ]
            
            return ConnectorResult.success_result(
                data=branch_list,
                row_count=len(branch_list)
            )
            
        except Exception as e:
            logger.error(f"Failed to list branches: {e}")
            return ConnectorResult.error_result(str(e))
    
    async def search_code(
        self,
        query: str,
        extension: Optional[str] = None
    ) -> ConnectorResult:
        """
        Search for code in the repository.
        
        Args:
            query: Search query
            extension: File extension to filter
            
        Returns:
            ConnectorResult with search results
        """
        await self.ensure_connected()
        
        try:
            loop = asyncio.get_event_loop()
            
            search_query = f"{query} repo:{self.config.org}/{self.config.repo}"
            if extension:
                search_query += f" extension:{extension}"
            
            results = await loop.run_in_executor(
                None,
                lambda: list(self._github.search_code(search_query))
            )
            
            matches = [
                {
                    "name": r.name,
                    "path": r.path,
                    "sha": r.sha,
                    "html_url": r.html_url
                }
                for r in results[:50]  # Limit results
            ]
            
            return ConnectorResult.success_result(
                data=matches,
                row_count=len(matches)
            )
            
        except Exception as e:
            logger.error(f"Failed to search code: {e}")
            return ConnectorResult.error_result(str(e))


# Register with the component registry
def _register():
    """Register the GitHub connector."""
    registry = get_registry()
    registry.register_connector("github", GitHubConnector)

_register()
