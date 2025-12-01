#!/usr/bin/env python3
"""
Data Indexing Script
====================

Index data from databases into the vector store.

Usage:
    python -m scripts.index_data --source mysql --table videos --limit 1000
    python -m scripts.index_data --source clickhouse --table view_patterns
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import get_config
from core.registry import get_registry
from rag.vectorstore.base import Document


async def index_mysql_table(
    table: str,
    limit: int,
    batch_size: int,
    config
) -> int:
    """Index data from MySQL table."""
    registry = get_registry()
    
    # Initialize MySQL connector
    mysql = registry.create_connector("mysql", config.connectors.mysql)
    await mysql.connect()
    
    # Initialize embedding model
    emb_config = config.model.embedding
    embedding = registry.create_embedding(emb_config.provider, emb_config)
    await embedding.load()
    
    # Initialize vector store
    vs_config = config.vector_store
    if vs_config.provider == "chroma":
        vector_store = registry.create_vector_store("chroma", vs_config.chroma)
    else:
        vector_store = registry.create_vector_store("lancedb", vs_config.lancedb)
    await vector_store.initialize()
    
    # Query data
    print(f"Fetching data from {table}...")
    
    if table == "videos":
        result = await mysql.query(
            f"SELECT id, title, description, category_id, tags FROM {table} LIMIT {limit}"
        )
    else:
        result = await mysql.query(f"SELECT * FROM {table} LIMIT {limit}")
    
    if not result.success:
        print(f"Error: {result.error}")
        return 0
    
    # Process in batches
    total_indexed = 0
    documents = []
    
    for row in result.data:
        # Create document content
        if table == "videos":
            content = f"Title: {row.get('title', '')}\n"
            content += f"Description: {row.get('description', '')}\n"
            content += f"Tags: {row.get('tags', '')}"
        else:
            content = str(row)
        
        doc = Document.create(
            content=content,
            metadata={
                "source": "mysql",
                "table": table,
                "id": row.get("id")
            }
        )
        documents.append(doc)
        
        # Index batch
        if len(documents) >= batch_size:
            print(f"Indexing batch of {len(documents)} documents...")
            
            # Generate embeddings
            texts = [d.content for d in documents]
            embeddings = await embedding.embed_documents(texts)
            
            for doc, emb in zip(documents, embeddings):
                doc.embedding = emb
            
            await vector_store.add_documents(documents, embeddings)
            total_indexed += len(documents)
            documents = []
    
    # Index remaining
    if documents:
        print(f"Indexing final batch of {len(documents)} documents...")
        texts = [d.content for d in documents]
        embeddings = await embedding.embed_documents(texts)
        
        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb
        
        await vector_store.add_documents(documents, embeddings)
        total_indexed += len(documents)
    
    # Cleanup
    await mysql.disconnect()
    await embedding.unload()
    await vector_store.close()
    
    return total_indexed


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Index data into the vector store"
    )
    
    parser.add_argument(
        "--source", "-s",
        type=str,
        choices=["mysql", "clickhouse"],
        default="mysql",
        help="Data source"
    )
    
    parser.add_argument(
        "--table", "-t",
        type=str,
        required=True,
        help="Table to index"
    )
    
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=1000,
        help="Maximum rows to index"
    )
    
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=100,
        help="Batch size for indexing"
    )
    
    args = parser.parse_args()
    
    print(f"TNA Intelligence Core - Data Indexer")
    print(f"=====================================")
    print(f"Source: {args.source}")
    print(f"Table: {args.table}")
    print(f"Limit: {args.limit}")
    print()
    
    config = get_config()
    
    if args.source == "mysql":
        count = await index_mysql_table(
            args.table,
            args.limit,
            args.batch_size,
            config
        )
    else:
        print("ClickHouse indexing not yet implemented")
        count = 0
    
    print(f"\nIndexed {count} documents")


if __name__ == "__main__":
    asyncio.run(main())
