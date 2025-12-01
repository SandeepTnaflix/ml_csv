"""
RAG Response Generator
======================

Generates responses using retrieved context and LLM.

Features:
- Context-aware generation
- Source citation
- Structured output
- Streaming support

Usage:
    from rag import RAGGenerator
    
    generator = RAGGenerator(llm)
    response = await generator.generate(query, context)
"""

import logging
from typing import Any, Dict, List, Optional, AsyncIterator
from dataclasses import dataclass

from models.base import BaseLLM, Message
from core.config import GeneratorConfig

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result from RAG generation."""
    query: str
    response: str
    context_used: str
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class RAGGenerator:
    """
    RAG response generator.
    
    Uses retrieved context to generate informed responses.
    """
    
    # Default prompt template
    DEFAULT_TEMPLATE = """You are a data analyst assistant for TNA Intelligence. 
Use the following context to answer the user's question. 
If the context doesn't contain relevant information, say so.
Always be specific and cite the data when possible.

Context:
{context}

Question: {query}

Provide a detailed, data-driven answer:"""

    SYSTEM_PROMPT = """You are a data analyst assistant for TNA Intelligence Core.
Your role is to analyze video metadata, view patterns, and engagement data.
Provide clear, actionable insights based on the data provided.
When relevant, suggest tags, identify anomalies, and explain correlations.
Be precise and cite specific data points from the context."""

    def __init__(
        self,
        llm: BaseLLM,
        config: Optional[GeneratorConfig] = None,
        template: Optional[str] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize the generator.
        
        Args:
            llm: Language model for generation
            config: Generator configuration
            template: Custom prompt template
            system_prompt: Custom system prompt
        """
        self.llm = llm
        self.config = config or GeneratorConfig()
        self.template = template or self.DEFAULT_TEMPLATE
        self.system_prompt = system_prompt or self.SYSTEM_PROMPT
    
    async def generate(
        self,
        query: str,
        context: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> GenerationResult:
        """
        Generate a response using query and context.
        
        Args:
            query: User query
            context: Retrieved context
            sources: Source documents info
            **kwargs: Additional LLM parameters
            
        Returns:
            GenerationResult with response
        """
        # Format prompt
        prompt = self.template.format(
            context=context[:self.config.max_context_length],
            query=query
        )
        
        # Build messages
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=prompt)
        ]
        
        # Generate response
        response = await self.llm.chat(messages, **kwargs)
        
        # Add sources if configured
        final_response = response.text
        if self.config.include_sources and sources:
            source_text = self._format_sources(sources)
            final_response = f"{response.text}\n\n{source_text}"
        
        return GenerationResult(
            query=query,
            response=final_response,
            context_used=context,
            sources=sources or [],
            metadata={
                "model": response.model,
                "usage": response.usage,
                "finish_reason": response.finish_reason
            }
        )
    
    async def generate_structured(
        self,
        query: str,
        context: str,
        output_schema: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a structured response matching a schema.
        
        Args:
            query: User query
            context: Retrieved context
            output_schema: Expected output structure
            **kwargs: Additional LLM parameters
            
        Returns:
            Structured response dictionary
        """
        # Build structured prompt
        schema_str = str(output_schema)
        
        prompt = f"""Using the following context, answer the query and format your response as a JSON object matching this schema:

Schema: {schema_str}

Context:
{context}

Query: {query}

Return ONLY valid JSON matching the schema:"""

        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=prompt)
        ]
        
        response = await self.llm.chat(messages, **kwargs)
        
        # Parse JSON from response
        import json
        try:
            # Extract JSON from response
            text = response.text.strip()
            if text.startswith("```"):
                # Remove markdown code blocks
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse structured response as JSON")
            return {"raw_response": response.text}
    
    async def stream_generate(
        self,
        query: str,
        context: str,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream the generated response.
        
        Args:
            query: User query
            context: Retrieved context
            **kwargs: Additional parameters
            
        Yields:
            Response tokens
        """
        prompt = self.template.format(
            context=context[:self.config.max_context_length],
            query=query
        )
        
        full_prompt = f"{self.system_prompt}\n\n{prompt}"
        
        async for token in self.llm.stream(full_prompt, **kwargs):
            yield token
    
    def _format_sources(self, sources: List[Dict[str, Any]]) -> str:
        """
        Format source citations.
        
        Args:
            sources: List of source info
            
        Returns:
            Formatted source string
        """
        if not sources:
            return ""
        
        lines = ["---", "**Sources:**"]
        
        for source in sources[:5]:  # Limit to 5 sources
            idx = source.get("index", "?")
            content = source.get("content", "")[:100]
            score = source.get("score", 0)
            
            lines.append(f"[{idx}] {content}... (relevance: {score:.2f})")
        
        return "\n".join(lines)
    
    async def summarize(
        self,
        documents: List[str],
        query: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Summarize multiple documents.
        
        Args:
            documents: List of document texts
            query: Optional focus query
            **kwargs: Additional parameters
            
        Returns:
            Summary text
        """
        # Combine documents
        combined = "\n\n---\n\n".join(documents)
        
        if query:
            prompt = f"""Summarize the following documents with focus on: {query}

Documents:
{combined}

Provide a concise summary:"""
        else:
            prompt = f"""Summarize the following documents:

Documents:
{combined}

Provide a concise summary:"""

        messages = [
            Message(role="system", content="You are a summarization assistant."),
            Message(role="user", content=prompt)
        ]
        
        response = await self.llm.chat(messages, **kwargs)
        return response.text
