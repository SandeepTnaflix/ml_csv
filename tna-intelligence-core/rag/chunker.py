"""
Text chunking utilities for RAG pipeline.
"""

from typing import List
from config import get_config


class TextChunker:
    """
    Chunks text into smaller pieces for embedding and retrieval.
    
    Supports multiple chunking strategies.
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Initialize text chunker.
        
        Args:
            chunk_size: Size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
        """
        config = get_config()
        self.chunk_size = chunk_size or config.rag.chunk_size
        self.chunk_overlap = chunk_overlap or config.rag.chunk_overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Chunk text into smaller pieces.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                for punct in ['. ', '.\n', '! ', '!\n', '? ', '?\n']:
                    last_punct = text.rfind(punct, start, end)
                    if last_punct != -1:
                        end = last_punct + 2
                        break
                else:
                    # Look for word boundary
                    last_space = text.rfind(' ', start, end)
                    if last_space != -1:
                        end = last_space + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def chunk_documents(self, documents: List[dict]) -> List[dict]:
        """
        Chunk a list of documents.
        
        Args:
            documents: List of documents with 'text' or 'content' field
            
        Returns:
            List of chunked documents with metadata
        """
        chunked_docs = []
        
        for doc_idx, doc in enumerate(documents):
            text = doc.get('text') or doc.get('content', '')
            chunks = self.chunk_text(text)
            
            for chunk_idx, chunk in enumerate(chunks):
                chunked_docs.append({
                    'text': chunk,
                    'document_id': doc.get('id', doc_idx),
                    'chunk_index': chunk_idx,
                    'total_chunks': len(chunks),
                    'metadata': doc.get('metadata', {})
                })
        
        return chunked_docs
