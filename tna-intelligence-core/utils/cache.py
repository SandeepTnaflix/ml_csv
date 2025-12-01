"""
Cache Utilities
===============

Caching utilities for query and embedding caching.
"""

import asyncio
import hashlib
import json
import logging
from typing import Any, Optional, Callable
from pathlib import Path
from functools import wraps

logger = logging.getLogger(__name__)


class CacheManager:
    """
    Cache manager supporting multiple backends.
    
    Supports:
    - Disk cache
    - Redis (optional)
    - Memory cache
    """
    
    def __init__(
        self,
        backend: str = "disk",
        directory: str = "./data/cache",
        redis_url: Optional[str] = None,
        ttl: int = 3600
    ):
        """
        Initialize cache manager.
        
        Args:
            backend: Cache backend ("disk", "redis", "memory")
            directory: Directory for disk cache
            redis_url: Redis URL for redis backend
            ttl: Default TTL in seconds
        """
        self.backend = backend
        self.directory = Path(directory)
        self.redis_url = redis_url
        self.ttl = ttl
        
        self._memory_cache: dict = {}
        self._disk_cache = None
        self._redis_client = None
        
        self._initialize()
    
    def _initialize(self):
        """Initialize the cache backend."""
        if self.backend == "disk":
            self.directory.mkdir(parents=True, exist_ok=True)
            try:
                import diskcache
                self._disk_cache = diskcache.Cache(str(self.directory))
            except ImportError:
                logger.warning("diskcache not installed, falling back to memory")
                self.backend = "memory"
                
        elif self.backend == "redis":
            try:
                import redis
                self._redis_client = redis.from_url(self.redis_url)
            except ImportError:
                logger.warning("redis not installed, falling back to memory")
                self.backend = "memory"
    
    def _make_key(self, key: str) -> str:
        """Create a cache key hash."""
        return hashlib.md5(key.encode()).hexdigest()
    
    async def get(self, key: str) -> Optional[Any]:
        """
        Get a value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None
        """
        cache_key = self._make_key(key)
        
        if self.backend == "memory":
            return self._memory_cache.get(cache_key)
            
        elif self.backend == "disk":
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None,
                lambda: self._disk_cache.get(cache_key)
            )
            
        elif self.backend == "redis":
            loop = asyncio.get_event_loop()
            value = await loop.run_in_executor(
                None,
                lambda: self._redis_client.get(cache_key)
            )
            if value:
                return json.loads(value)
            return None
    
    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None
    ) -> None:
        """
        Set a value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: TTL in seconds (uses default if not specified)
        """
        cache_key = self._make_key(key)
        ttl = ttl or self.ttl
        
        if self.backend == "memory":
            self._memory_cache[cache_key] = value
            
        elif self.backend == "disk":
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._disk_cache.set(cache_key, value, expire=ttl)
            )
            
        elif self.backend == "redis":
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._redis_client.setex(
                    cache_key,
                    ttl,
                    json.dumps(value, default=str)
                )
            )
    
    async def delete(self, key: str) -> None:
        """Delete a key from cache."""
        cache_key = self._make_key(key)
        
        if self.backend == "memory":
            self._memory_cache.pop(cache_key, None)
            
        elif self.backend == "disk":
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._disk_cache.delete(cache_key)
            )
            
        elif self.backend == "redis":
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._redis_client.delete(cache_key)
            )
    
    async def clear(self) -> None:
        """Clear all cached values."""
        if self.backend == "memory":
            self._memory_cache.clear()
            
        elif self.backend == "disk":
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._disk_cache.clear)
            
        elif self.backend == "redis":
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._redis_client.flushdb)


def cached(
    cache_manager: CacheManager,
    key_prefix: str = "",
    ttl: Optional[int] = None
):
    """
    Decorator for caching async function results.
    
    Args:
        cache_manager: CacheManager instance
        key_prefix: Prefix for cache keys
        ttl: TTL in seconds
        
    Usage:
        @cached(cache, "embeddings")
        async def get_embedding(text: str):
            ...
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Build cache key from arguments
            key_parts = [key_prefix, func.__name__]
            key_parts.extend(str(a) for a in args)
            key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
            cache_key = ":".join(key_parts)
            
            # Try to get from cache
            cached_value = await cache_manager.get(cache_key)
            if cached_value is not None:
                return cached_value
            
            # Call function and cache result
            result = await func(*args, **kwargs)
            await cache_manager.set(cache_key, result, ttl=ttl)
            
            return result
        
        return wrapper
    return decorator
