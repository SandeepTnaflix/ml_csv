from __future__ import annotations

"""Common model adapter definitions."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(slots=True)
class ModelResponse:
    """Normalized structure returned by all model adapters."""

    text: str
    function_call: Optional[Dict[str, Any]] = None


class ModelAdapter(ABC):
    """Interface implemented by every model provider."""

    def __init__(self, *, model_name: str, **runtime_options: Any) -> None:
        self._model_name = model_name
        self._runtime_options = runtime_options

    @property
    def model_name(self) -> str:
        """Return the backing model identifier."""
        return self._model_name

    @abstractmethod
    async def generate_response(
        self,
        prompt: str,
        *,
        functions: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        """Invoke the underlying LLM and return a normalized response."""

