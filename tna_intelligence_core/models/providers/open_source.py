from __future__ import annotations

"""Adapter for open-source instruction-tuned models."""

import asyncio
from typing import Any, Dict, List, Optional

from .base import ModelAdapter, ModelResponse


class QLoRAReadyModel(ModelAdapter):
    """Adapter that can point to vLLM, llama.cpp, or similar runtimes."""

    def __init__(
        self,
        *,
        model_name: str = 'mistral-7b-instruct',
        client: Any | None = None,
        default_function_name: str = 'dataset_intelligence_summary',
        **runtime_options: Any,
    ) -> None:
        super().__init__(model_name=model_name, **runtime_options)
        self._client = client
        self._default_function_name = default_function_name

    async def generate_response(
        self,
        prompt: str,
        *,
        functions: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        """Generate a response using the configured runtime or a fallback stub."""
        if self._client is not None:
            response = await self._client.generate(
                prompt=prompt,
                functions=functions,
                **self._runtime_options,
            )
            return ModelResponse(
                text=response.get('text', ''),
                function_call=response.get('function_call'),
            )
        # Deterministic stub for environments without an LLM runtime.
        await asyncio.sleep(0)
        payload = {
            'summary': 'Stubbed summary generated without an LLM runtime.',
            'correlations': ['Views peak on weekends'],
            'anomalies': ['High bounce rate on mobile'],
            'suggested_tags': ['needs-review', 'heatmap-trend'],
            'next_steps': ['Schedule analyst deep-dive'],
        }
        function_name = self._default_function_name
        if functions:
            function_name = functions[0]['name']
        return ModelResponse(
            text=payload['summary'],
            function_call={'name': function_name, 'arguments': payload},
        )

