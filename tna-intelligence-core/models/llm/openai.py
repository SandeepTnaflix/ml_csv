"""
OpenAI LLM Implementation
=========================

LLM implementation using the OpenAI API.

Supports:
- GPT-4, GPT-4-Turbo
- GPT-3.5-Turbo
- Function/Tool calling

Usage:
    from models.llm import OpenAILLM
    from core.config import LLMConfig
    
    config = LLMConfig(provider="openai", model_name="gpt-4-turbo-preview")
    llm = OpenAILLM(config)
    
    async with llm:
        response = await llm.generate("Explain this pattern...")
"""

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional, AsyncIterator

from models.base import (
    BaseLLM,
    LLMResponse,
    Message,
    ModelStatus,
    ToolDefinition,
    ToolCall
)
from core.config import LLMConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """
    OpenAI API-based LLM.
    
    Uses the OpenAI Python client for API access.
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize the OpenAI LLM.
        
        Args:
            config: LLM configuration
        """
        super().__init__(config)
        self._client = None
        self._async_client = None
    
    async def load(self) -> bool:
        """
        Initialize the OpenAI client.
        
        Returns:
            True if successfully initialized
        """
        self._set_status(ModelStatus.LOADING)
        
        try:
            from openai import OpenAI, AsyncOpenAI
            
            # Get API key from environment
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            
            self._client = OpenAI(api_key=api_key)
            self._async_client = AsyncOpenAI(api_key=api_key)
            
            self._set_status(ModelStatus.LOADED)
            logger.info(f"OpenAI client initialized for {self.config.model_name}")
            return True
            
        except ImportError:
            error = "openai package not installed"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to initialize OpenAI client: {e}"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise RuntimeError(error)
    
    async def unload(self) -> None:
        """Close the OpenAI client."""
        self._client = None
        self._async_client = None
        self._set_status(ModelStatus.UNLOADED)
        logger.info("OpenAI client closed")
    
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stop: Stop sequences
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse with generated text
        """
        if not self.is_loaded:
            await self.load()
        
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        
        try:
            response = await self._async_client.chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                **kwargs
            )
            
            choice = response.choices[0]
            
            return LLMResponse(
                text=choice.message.content or "",
                finish_reason=choice.finish_reason,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            )
            
        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            raise RuntimeError(f"Generation failed: {e}")
    
    async def chat(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[ToolDefinition]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response from chat messages.
        
        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            tools: Available tools for function calling
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse with generated text
        """
        if not self.is_loaded:
            await self.load()
        
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        
        # Convert messages to dict format
        message_dicts = [m.to_dict() for m in messages]
        
        # Build request
        request_kwargs = {
            "model": self.config.model_name,
            "messages": message_dicts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **kwargs
        }
        
        # Add tools if provided
        if tools:
            request_kwargs["tools"] = [t.to_dict() for t in tools]
        
        try:
            response = await self._async_client.chat.completions.create(**request_kwargs)
            
            choice = response.choices[0]
            message = choice.message
            
            # Handle tool calls
            tool_calls = None
            if message.tool_calls:
                tool_calls = [
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=eval(tc.function.arguments)  # Parse JSON
                    )
                    for tc in message.tool_calls
                ]
            
            return LLMResponse(
                text=message.content or "",
                finish_reason=choice.finish_reason,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                metadata={
                    "tool_calls": tool_calls
                } if tool_calls else {}
            )
            
        except Exception as e:
            logger.error(f"OpenAI chat failed: {e}")
            raise RuntimeError(f"Chat failed: {e}")
    
    async def stream(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream generated text token by token.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Yields:
            Generated tokens as strings
        """
        if not self.is_loaded:
            await self.load()
        
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        
        try:
            stream = await self._async_client.chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                **kwargs
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"OpenAI streaming failed: {e}")
            raise RuntimeError(f"Streaming failed: {e}")
    
    async def generate_with_tools(
        self,
        messages: List[Message],
        tools: List[ToolDefinition],
        tool_executor: callable,
        max_iterations: int = 5,
        **kwargs
    ) -> LLMResponse:
        """
        Generate with tool/function calling support.
        
        Automatically executes tools and continues conversation.
        
        Args:
            messages: Initial messages
            tools: Available tools
            tool_executor: Function to execute tools
            max_iterations: Maximum tool call iterations
            **kwargs: Additional parameters
            
        Returns:
            Final LLMResponse after tool execution
        """
        current_messages = list(messages)
        
        for _ in range(max_iterations):
            response = await self.chat(
                current_messages,
                tools=tools,
                **kwargs
            )
            
            # Check for tool calls
            tool_calls = response.metadata.get("tool_calls")
            if not tool_calls:
                return response
            
            # Execute tools
            for tool_call in tool_calls:
                result = await tool_executor(tool_call)
                
                # Add tool result to messages
                current_messages.append(Message(
                    role="assistant",
                    content=response.text
                ))
                current_messages.append(Message(
                    role="tool",
                    content=str(result.result) if result.success else f"Error: {result.error}",
                    name=tool_call.name
                ))
        
        # Max iterations reached
        return await self.chat(current_messages, **kwargs)


# Register with the component registry
def _register():
    """Register the OpenAI LLM."""
    registry = get_registry()
    registry.register_llm("openai", OpenAILLM)

_register()
