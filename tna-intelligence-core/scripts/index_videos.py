"""
Batch indexer script for indexing videos into vector store.

Usage:
    python -m scripts.index_videos --batch-size 1000 --limit 10000
"""

import asyncio
import argparse
from typing import List, Dict, Any
from tqdm import tqdm

from config import get_global_config
from connectors import create_mysql_connector
from rag import create_embedding_model, create_vector_store, create_indexer, Document, generate_doc_id


async def fetch_videos(
    mysql_conn,
    offset: int = 0,
    limit: int = 1000
) -> List[Dict[str, Any]]:
    """Fetch videos from MySQL."""
    query = """
    SELECT 
        video_id,
        title,
        description,
        tags,
        category,
        duration,
        upload_date
    FROM videos
    WHERE status = 'active'
    ORDER BY video_id
    LIMIT %s OFFSET %s
    """
    
    results = await mysql_conn.execute(query, (limit, offset), dict_cursor=True)
    return results


async def index_videos(
    batch_size: int = 1000,
    limit: Optional[int] = None,
    start_offset: int = 0
):
    """
    Index videos into vector store.
    
    Args:
        batch_size: Number of videos per batch
        limit: Total number of videos to index (None for all)
        start_offset: Starting offset in database
    """
    print("🚀 Starting video indexing...")
    
    # Load configuration
    config = get_global_config()
    
    # Initialize connectors
    print("🔌 Connecting to MySQL...")
    mysql_conn = await create_mysql_connector(config.databases['mysql'].model_dump())
    
    # Initialize RAG components
    print("📦 Loading embedding model...")
    embedding_model = await create_embedding_model(config.embeddings.model_dump())
    
    print("🗄️  Connecting to vector store...")
    vector_store = create_vector_store(config.vector_store.model_dump())
    await vector_store.connect()
    
    # Create indexer
    indexer = await create_indexer(
        embedding_model=embedding_model,
        vector_store=vector_store,
        config=config.rag.model_dump()
    )
    
    # Index videos
    offset = start_offset
    total_indexed = 0
    total_chunks = 0
    
    print(f"📚 Starting indexing (batch_size={batch_size})...\n")
    
    while True:
        # Check limit
        if limit and total_indexed >= limit:
            break
        
        # Fetch batch
        fetch_limit = min(batch_size, limit - total_indexed) if limit else batch_size
        videos = await fetch_videos(mysql_conn, offset=offset, limit=fetch_limit)
        
        if not videos:
            print("✅ No more videos to index")
            break
        
        # Convert to documents
        documents = []
        for video in videos:
            # Create document content
            content_parts = [
                f"Title: {video['title']}",
                f"Description: {video['description'] or 'No description'}",
                f"Category: {video['category']}",
                f"Tags: {video['tags'] or 'No tags'}",
                f"Duration: {video['duration']} seconds"
            ]
            content = "\n".join(content_parts)
            
            # Create document
            doc = Document(
                id=f"video_{video['video_id']}",
                content=content,
                metadata={
                    'video_id': video['video_id'],
                    'title': video['title'],
                    'category': video['category'],
                    'upload_date': str(video['upload_date']),
                    'type': 'video_metadata'
                }
            )
            documents.append(doc)
        
        # Index batch
        print(f"Indexing videos {offset} to {offset + len(videos)}...")
        stats = await indexer.index_documents(documents, batch_size=100, show_progress=True)
        
        total_indexed += stats['processed_documents']
        total_chunks += stats['total_chunks']
        
        print(f"✅ Batch complete: {stats['processed_documents']} videos, {stats['total_chunks']} chunks")
        print(f"📊 Total progress: {total_indexed} videos, {total_chunks} chunks\n")
        
        offset += len(videos)
    
    # Print final statistics
    print("\n" + "="*60)
    print("✨ Indexing Complete!")
    print("="*60)
    print(f"Total videos indexed: {total_indexed}")
    print(f"Total chunks created: {total_chunks}")
    print(f"Average chunks per video: {total_chunks / total_indexed:.2f}")
    
    # Get indexer stats
    index_stats = await indexer.get_stats()
    print(f"Total vectors in store: {index_stats['total_vectors']}")
    print(f"Embedding dimension: {index_stats['embedding_dim']}")
    
    # Cleanup
    await mysql_conn.disconnect()
    await vector_store.disconnect()
    await embedding_model.unload()
    
    print("\n✅ All done!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Index videos into vector store")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Number of videos per batch"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Total number of videos to index (default: all)"
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting offset in database"
    )
    
    args = parser.parse_args()
    
    asyncio.run(index_videos(
        batch_size=args.batch_size,
        limit=args.limit,
        start_offset=args.offset
    ))


if __name__ == "__main__":
    main()
