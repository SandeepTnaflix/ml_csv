"""
Ollama model implementation for local model inference.
"""

import json
from typing import Any, Dict, List, Optional, Union
import aiohttp
from .base import ModelInterface, ModelResponse, FunctionCall


class OllamaModel(ModelInterface):
    """
    Ollama model implementation.
    
    Supports local models like Mistral 7B, Phi-3, Qwen 2.5 via Ollama.
    """
    
    def __init__(
        self,
        model_name: str = "mistral:7b",
        base_url: str = "http://localhost:11434",
        timeout: int = 300
    ):
        """
        Initialize Ollama model.
        
        Args:
            model_name: Name of the Ollama model
            base_url: Ollama API base URL
            timeout: Request timeout in seconds
        """
        self.model_name = model_name
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self._session
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> ModelResponse:
        """
        Generate text completion using Ollama.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            ModelResponse with generated content
        """
        session = await self._get_session()
        
        # Combine system prompt and user prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                **kwargs
            }
        }
        
        async with session.post(
            f"{self.base_url}/api/generate",
            json=payload
        ) as response:
            response.raise_for_status()
            result = await response.json()
            
            return ModelResponse(
                content=result.get("response", ""),
                usage={
                    "prompt_tokens": result.get("prompt_eval_count", 0),
                    "completion_tokens": result.get("eval_count", 0),
                    "total_tokens": result.get("prompt_eval_count", 0) + result.get("eval_count", 0)
                }
            )
    
    async def function_call(
        self,
        prompt: str,
        functions: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs
    ) -> ModelResponse:
        """
        Generate response with function calling support.
        
        Note: Ollama's function calling support varies by model.
        This implementation uses structured output prompting.
        
        Args:
            prompt: User prompt
            functions: List of available functions
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            ModelResponse with content and function_calls
        """
        # Build function descriptions for the prompt
        functions_desc = "\n".join([
            f"- {func['name']}: {func.get('description', '')}"
            for func in functions
        ])
        
        enhanced_prompt = f"""{prompt}

Available functions:
{functions_desc}

Respond in JSON format with your reasoning and any function calls needed.
Format: {{"reasoning": "...", "function_calls": [{{"name": "function_name", "arguments": {{...}}}}]}}
"""
        
        response = await self.generate(
            prompt=enhanced_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            **kwargs
        )
        
        # Try to parse function calls from response
        function_calls = self._parse_function_calls(response.content, functions)
        
        return ModelResponse(
            content=response.content,
            function_calls=function_calls if function_calls else None,
            usage=response.usage
        )
    
    def _parse_function_calls(
        self,
        content: str,
        functions: List[Dict[str, Any]]
    ) -> Optional[List[FunctionCall]]:
        """
        Parse function calls from model response.
        
        Args:
            content: Model response content
            functions: Available functions
            
        Returns:
            List of FunctionCall objects or None
        """
        # Try to extract JSON from response
        try:
            # Look for JSON in the response
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                parsed = json.loads(json_str)
                
                if 'function_calls' in parsed:
                    return [
                        FunctionCall(**fc) for fc in parsed['function_calls']
                    ]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        
        return None
    
    async def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings using Ollama.
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            Single embedding vector or list of embedding vectors
        """
        session = await self._get_session()
        
        is_single = isinstance(text, str)
        texts = [text] if is_single else text
        
        embeddings = []
        for t in texts:
            payload = {
                "model": self.model_name,
                "prompt": t
            }
            
            async with session.post(
                f"{self.base_url}/api/embeddings",
                json=payload
            ) as response:
                response.raise_for_status()
                result = await response.json()
                embeddings.append(result.get("embedding", []))
        
        return embeddings[0] if is_single else embeddings
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model metadata
        """
        return {
            "provider": "ollama",
            "model_name": self.model_name,
            "base_url": self.base_url
        }
    
    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
