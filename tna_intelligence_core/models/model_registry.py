from __future__ import annotations

"""Registry that keeps track of available model adapters."""

from typing import Any, Callable, Dict


class ModelRegistry:
    """Simple in-memory registry used by the orchestrator."""

    def __init__(self) -> None:
        self._providers: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str, factory: Callable[..., Any]) -> None:
        """Register a provider factory under a friendly name."""
        self._providers[name] = factory

    def create(self, name: str, **kwargs: Any) -> Any:
        """Instantiate a provider by name."""
        if name not in self._providers:
            raise KeyError(f'Unknown model provider: {name}')
        return self._providers[name](**kwargs)

