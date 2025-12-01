"""
TNA Intelligence Core - Pipelines
=================================

Data processing pipelines:
- Ingestion: Data import and preprocessing
- Indexing: Batch embedding and indexing
- RAG: Retrieval-augmented generation
"""

from pipelines.ingestion import IngestionPipeline
from pipelines.indexing import IndexingPipeline

__all__ = [
    "IngestionPipeline",
    "IndexingPipeline",
]
