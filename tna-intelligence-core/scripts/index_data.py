"""
Batch indexing script for pre-indexing data into vector store.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tna_intelligence_core.config import load_config
from tna_intelligence_core.connectors import MySQLConnector, ClickHouseConnector
from tna_intelligence_core.rag import (
    create_embedding_engine,
    create_vector_store,
    create_chunking_strategy
)
from tna_intelligence_core.pipelines import IndexingPipeline


async def main():
    """Main indexing function."""
    print("TNA Intelligence Core - Batch Indexing Script")
    print("=" * 50)
    
    # Load configuration
    config = load_config()
    
    # Initialize components
    print("\n1. Initializing components...")
    
    # Embedding engine
    embedding_engine = create_embedding_engine(config.embedding.dict())
    await embedding_engine.load()
    print("   ✓ Embedding engine loaded")
    
    # Vector store
    vector_store = create_vector_store(config.vector_store.dict())
    print("   ✓ Vector store initialized")
    
    # Chunking strategy
    chunking_config = {
        "strategy": "sentence_aware",
        "chunk_size": config.rag.chunk_size,
        "chunk_overlap": config.rag.chunk_overlap
    }
    chunking_strategy = create_chunking_strategy(chunking_config)
    print("   ✓ Chunking strategy initialized")
    
    # Indexing pipeline
    pipeline = IndexingPipeline(
        embedding_engine=embedding_engine,
        vector_store=vector_store,
        chunking_strategy=chunking_strategy,
        batch_size=config.indexing.batch_size,
        workers=config.indexing.workers
    )
    print("   ✓ Indexing pipeline initialized")
    
    # Connect to databases
    print("\n2. Connecting to databases...")
    
    mysql_conn = None
    if config.connectors.mysql.enabled:
        mysql_conn = MySQLConnector(config.connectors.mysql.dict())
        await mysql_conn.connect()
        print("   ✓ MySQL connected")
    
    clickhouse_conn = None
    if config.connectors.clickhouse.enabled:
        clickhouse_conn = ClickHouseConnector(config.connectors.clickhouse.dict())
        await clickhouse_conn.connect()
        print("   ✓ ClickHouse connected")
    
    # Index data
    print("\n3. Starting indexing...")
    
    if mysql_conn:
        print("   Indexing video metadata from MySQL...")
        stats = await pipeline.index_videos(
            mysql_connector=mysql_conn,
            checkpoint_interval=config.indexing.checkpoint_interval
        )
        print(f"\n   Indexing complete:")
        print(f"   - Videos processed: {stats['total_processed']}")
        print(f"   - Documents indexed: {stats['total_indexed']}")
        print(f"   - Errors: {stats['errors']}")
    
    # Cleanup
    print("\n4. Cleaning up...")
    if mysql_conn:
        await mysql_conn.disconnect()
    if clickhouse_conn:
        await clickhouse_conn.disconnect()
    
    print("\n✓ Indexing complete!")


if __name__ == "__main__":
    asyncio.run(main())
