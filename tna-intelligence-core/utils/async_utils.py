"""
Async Utilities
===============

Async helpers and utilities.
"""

import asyncio
from typing import Any, Callable, List, TypeVar, Coroutine
from concurrent.futures import ThreadPoolExecutor

T = TypeVar('T')


async def run_async(func: Callable[..., T], *args, **kwargs) -> T:
    """
    Run a sync function in an async context.
    
    Args:
        func: Sync function to run
        *args: Function arguments
        **kwargs: Function keyword arguments
        
    Returns:
        Function result
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: func(*args, **kwargs))


async def gather_with_limit(
    coros: List[Coroutine],
    limit: int = 10
) -> List[Any]:
    """
    Run coroutines with concurrency limit.
    
    Args:
        coros: List of coroutines
        limit: Maximum concurrent coroutines
        
    Returns:
        List of results
    """
    semaphore = asyncio.Semaphore(limit)
    
    async def limited(coro):
        async with semaphore:
            return await coro
    
    return await asyncio.gather(*[limited(c) for c in coros])


async def retry_async(
    func: Callable[..., Coroutine],
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    *args,
    **kwargs
) -> Any:
    """
    Retry an async function with exponential backoff.
    
    Args:
        func: Async function to retry
        max_retries: Maximum retry attempts
        delay: Initial delay between retries
        backoff: Backoff multiplier
        exceptions: Exceptions to catch and retry
        *args: Function arguments
        **kwargs: Function keyword arguments
        
    Returns:
        Function result
        
    Raises:
        Last exception if all retries fail
    """
    last_exception = None
    current_delay = delay
    
    for attempt in range(max_retries + 1):
        try:
            return await func(*args, **kwargs)
        except exceptions as e:
            last_exception = e
            if attempt < max_retries:
                await asyncio.sleep(current_delay)
                current_delay *= backoff
    
    raise last_exception


class AsyncBatcher:
    """
    Batches async operations for efficiency.
    
    Useful for batching embedding requests or database queries.
    """
    
    def __init__(
        self,
        batch_fn: Callable[[List[Any]], Coroutine],
        batch_size: int = 32,
        flush_interval: float = 0.1
    ):
        """
        Initialize batcher.
        
        Args:
            batch_fn: Function that processes a batch
            batch_size: Maximum batch size
            flush_interval: Time to wait before flushing partial batch
        """
        self.batch_fn = batch_fn
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        
        self._queue: List[tuple] = []
        self._lock = asyncio.Lock()
        self._flush_task = None
    
    async def add(self, item: Any) -> Any:
        """
        Add an item to the batch.
        
        Args:
            item: Item to process
            
        Returns:
            Result for this item
        """
        future = asyncio.Future()
        
        async with self._lock:
            self._queue.append((item, future))
            
            if len(self._queue) >= self.batch_size:
                await self._flush()
            elif self._flush_task is None:
                self._flush_task = asyncio.create_task(self._delayed_flush())
        
        return await future
    
    async def _delayed_flush(self):
        """Flush after interval."""
        await asyncio.sleep(self.flush_interval)
        async with self._lock:
            if self._queue:
                await self._flush()
            self._flush_task = None
    
    async def _flush(self):
        """Process the current batch."""
        if not self._queue:
            return
        
        batch = self._queue
        self._queue = []
        
        items = [item for item, _ in batch]
        futures = [future for _, future in batch]
        
        try:
            results = await self.batch_fn(items)
            
            for future, result in zip(futures, results):
                if not future.done():
                    future.set_result(result)
                    
        except Exception as e:
            for future in futures:
                if not future.done():
                    future.set_exception(e)
