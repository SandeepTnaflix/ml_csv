from __future__ import annotations

"""Async ingestion utilities for ClickHouse -> vector store."""

from typing import Any, Dict

from tna_intelligence_core.connectors.clickhouse import ClickHouseConnector
from tna_intelligence_core.rag.rag_pipeline import RAGPipeline


class AsyncIngestionPipeline:
    """Continuously ingest ClickHouse datasets into the vector store."""

    def __init__(
        self,
        *,
        clickhouse_connector: ClickHouseConnector,
        rag_pipeline: RAGPipeline,
        batch_size: int = 5000,
        concurrency: int = 4,
    ) -> None:
        self._clickhouse = clickhouse_connector
        self._rag_pipeline = rag_pipeline
        self._batch_size = batch_size
        self._concurrency = concurrency

    async def ingest_dataset(self, *, dataset_name: str) -> int:
        """Ingest a named dataset into the vector store."""
        rows = await self._clickhouse.fetch_view_patterns(identifier=dataset_name, limit=self._batch_size)
        documents = [self._format_row(row) for row in rows]
        await self._rag_pipeline.upsert(documents)
        return len(documents)

    def _format_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a ClickHouse row into a vector-store friendly format."""
        return {
            'id': str(row.get('identifier', 'unknown')),
            'text': str(row),
            'metadata': row,
        }

