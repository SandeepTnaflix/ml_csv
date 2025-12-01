"""
Script to pre-index database content into vector store.
"""

import asyncio
from typing import List, Dict, Any, Optional
from config import ConfigManager
from connectors.mysql_connector import MySQLConnector
from rag.rag_manager import RAGManager
from models.model_factory import create_model


async def index_video_metadata(
    batch_size: int = 1000,
    limit: Optional[int] = None
):
    """
    Index video metadata from MySQL into vector store.
    
    Args:
        batch_size: Number of videos to process per batch
        limit: Maximum number of videos to index (None for all)
    """
    config = ConfigManager.get_instance().config
    
    # Initialize connectors
    mysql = MySQLConnector()
    await mysql.connect()
    
    # Initialize RAG manager
    model = create_model()
    rag = RAGManager(model=model)
    
    print("Starting video metadata indexing...")
    
    # Query videos in batches
    offset = 0
    total_indexed = 0
    
    while True:
        query = """
        SELECT 
            video_id,
            title,
            description,
            category,
            tags
        FROM videos
        ORDER BY video_id
        LIMIT %(limit)s OFFSET %(offset)s
        """
        
        params = {"limit": batch_size, "offset": offset}
        videos = await mysql.execute_query(query, params)
        
        if not videos:
            break
        
        # Prepare documents for indexing
        documents = []
        for video in videos:
            # Combine text fields
            text_parts = []
            if video.get('title'):
                text_parts.append(f"Title: {video['title']}")
            if video.get('description'):
                text_parts.append(f"Description: {video['description']}")
            if video.get('category'):
                text_parts.append(f"Category: {video['category']}")
            if video.get('tags'):
                text_parts.append(f"Tags: {video['tags']}")
            
            documents.append({
                'id': video['video_id'],
                'text': ' '.join(text_parts),
                'metadata': {
                    'video_id': video['video_id'],
                    'category': video.get('category'),
                    'type': 'video_metadata'
                }
            })
        
        # Index batch
        ids = await rag.index_documents(documents)
        total_indexed += len(ids)
        
        print(f"Indexed {total_indexed} documents (offset: {offset})")
        
        offset += batch_size
        
        if limit and total_indexed >= limit:
            break
    
    await mysql.disconnect()
    print(f"Indexing complete. Total documents indexed: {total_indexed}")


if __name__ == "__main__":
    import sys
    
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    
    asyncio.run(index_video_metadata(batch_size=batch_size, limit=limit))
