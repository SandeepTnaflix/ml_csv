"""
Ingestion Pipeline
==================

Async pipeline for ingesting data from various sources.

Features:
- Multi-source ingestion
- Async processing
- Progress tracking
- Error handling
"""

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime

from core.config import Config
from connectors.base import BaseConnector

logger = logging.getLogger(__name__)


@dataclass
class IngestionTask:
    """A single ingestion task."""
    source: str
    query: str
    processor: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionResult:
    """Result of ingestion."""
    source: str
    records_processed: int
    records_failed: int
    duration_ms: float
    errors: List[str] = field(default_factory=list)


class IngestionPipeline:
    """
    Async data ingestion pipeline.
    
    Ingests data from multiple sources with:
    - Parallel processing
    - Progress callbacks
    - Error handling
    - Rate limiting
    """
    
    def __init__(
        self,
        config: Config,
        batch_size: int = 1000,
        max_workers: int = 4
    ):
        """
        Initialize ingestion pipeline.
        
        Args:
            config: Configuration
            batch_size: Records per batch
            max_workers: Maximum parallel workers
        """
        self.config = config
        self.batch_size = batch_size
        self.max_workers = max_workers
        self._connectors: Dict[str, BaseConnector] = {}
    
    def register_connector(self, name: str, connector: BaseConnector):
        """Register a data source connector."""
        self._connectors[name] = connector
    
    async def run(
        self,
        tasks: List[IngestionTask],
        on_progress: Optional[Callable[[str, int, int], None]] = None
    ) -> List[IngestionResult]:
        """
        Run ingestion tasks.
        
        Args:
            tasks: List of ingestion tasks
            on_progress: Progress callback (source, current, total)
            
        Returns:
            List of ingestion results
        """
        results = []
        
        semaphore = asyncio.Semaphore(self.max_workers)
        
        async def run_task(task: IngestionTask) -> IngestionResult:
            async with semaphore:
                return await self._process_task(task, on_progress)
        
        results = await asyncio.gather(*[run_task(t) for t in tasks])
        
        return results
    
    async def _process_task(
        self,
        task: IngestionTask,
        on_progress: Optional[Callable]
    ) -> IngestionResult:
        """Process a single ingestion task."""
        start_time = datetime.now()
        records_processed = 0
        records_failed = 0
        errors = []
        
        connector = self._connectors.get(task.source)
        if not connector:
            return IngestionResult(
                source=task.source,
                records_processed=0,
                records_failed=0,
                duration_ms=0,
                errors=[f"Unknown source: {task.source}"]
            )
        
        try:
            await connector.ensure_connected()
            
            # Execute query
            result = await connector.query(task.query)
            
            if not result.success:
                errors.append(result.error or "Unknown error")
            else:
                # Process records
                data = result.data if isinstance(result.data, list) else [result.data]
                
                for i, record in enumerate(data):
                    try:
                        if task.processor:
                            await task.processor(record)
                        records_processed += 1
                        
                        if on_progress and i % 100 == 0:
                            on_progress(task.source, i, len(data))
                            
                    except Exception as e:
                        records_failed += 1
                        errors.append(f"Record {i}: {str(e)}")
                
        except Exception as e:
            logger.error(f"Ingestion failed for {task.source}: {e}")
            errors.append(str(e))
        
        end_time = datetime.now()
        duration_ms = (end_time - start_time).total_seconds() * 1000
        
        return IngestionResult(
            source=task.source,
            records_processed=records_processed,
            records_failed=records_failed,
            duration_ms=duration_ms,
            errors=errors
        )
    
    async def stream_ingest(
        self,
        source: str,
        query: str,
        processor: Callable
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Stream ingestion with yield.
        
        Args:
            source: Source name
            query: Query to execute
            processor: Record processor
            
        Yields:
            Processed records
        """
        connector = self._connectors.get(source)
        if not connector:
            raise ValueError(f"Unknown source: {source}")
        
        await connector.ensure_connected()
        result = await connector.query(query)
        
        if result.success:
            data = result.data if isinstance(result.data, list) else [result.data]
            
            for record in data:
                processed = await processor(record)
                yield processed
