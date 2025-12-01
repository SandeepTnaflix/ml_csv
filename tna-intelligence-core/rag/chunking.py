"""
Text chunking strategies for RAG pipeline.
"""

from typing import List
from abc import ABC, abstractmethod


class BaseChunkingStrategy(ABC):
    """Base interface for chunking strategies."""
    
    @abstractmethod
    def chunk(self, text: str) -> List[str]:
        """
        Split text into chunks.
        
        Args:
            text: Input text
            
        Returns:
            List of text chunks
        """
        pass


class FixedSizeChunking(BaseChunkingStrategy):
    """
    Fixed-size chunking strategy.
    
    Splits text into fixed-size chunks with overlap.
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize fixed-size chunking.
        
        Args:
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, text: str) -> List[str]:
        """
        Split text into fixed-size chunks.
        
        Args:
            text: Input text
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        return chunks


class SentenceAwareChunking(BaseChunkingStrategy):
    """
    Sentence-aware chunking strategy.
    
    Splits text at sentence boundaries while respecting chunk size limits.
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize sentence-aware chunking.
        
        Args:
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, text: str) -> List[str]:
        """
        Split text into sentence-aware chunks.
        
        Args:
            text: Input text
            
        Returns:
            List of text chunks
        """
        import re
        
        # Split by sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        if not sentences:
            return [text]
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If adding this sentence exceeds chunk size, start new chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                
                # Handle overlap: keep last N characters
                overlap_text = " ".join(current_chunk)
                if len(overlap_text) > self.chunk_overlap:
                    overlap_text = overlap_text[-self.chunk_overlap:]
                    current_chunk = [overlap_text, sentence]
                    current_length = len(overlap_text) + sentence_length
                else:
                    current_chunk = [sentence]
                    current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length + 1  # +1 for space
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks if chunks else [text]


def create_chunking_strategy(config: dict) -> BaseChunkingStrategy:
    """
    Factory function to create chunking strategy.
    
    Args:
        config: Chunking configuration
        
    Returns:
        Chunking strategy instance
    """
    strategy_type = config.get("strategy", "fixed_size").lower()
    chunk_size = config.get("chunk_size", 512)
    chunk_overlap = config.get("chunk_overlap", 50)
    
    if strategy_type == "fixed_size":
        return FixedSizeChunking(chunk_size, chunk_overlap)
    elif strategy_type == "sentence_aware":
        return SentenceAwareChunking(chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unsupported chunking strategy: {strategy_type}")
