from __future__ import annotations

"""Base classes shared across all TNA intelligence agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from tna_intelligence_core.models.providers.base import ModelAdapter
    from tna_intelligence_core.rag.rag_pipeline import RAGPipeline


@dataclass(slots=True)
class AgentContext:
    """Execution context propagated across agent calls."""

    request_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentResponse:
    """Canonical structure returned by every agent."""

    summary: str
    correlations: List[str]
    anomalies: List[str]
    suggested_tags: List[str]
    next_steps: List[str]
    raw_model_output: Optional[Dict[str, Any]] = None


class BaseAgent(ABC):
    """Shared life-cycle for all agents."""

    def __init__(self, *, model: 'ModelAdapter', rag_pipeline: 'RAGPipeline'):
        self._model = model
        self._rag_pipeline = rag_pipeline

    @property
    def model(self) -> 'ModelAdapter':
        """Return the model adapter used by the agent."""
        return self._model

    @property
    def rag_pipeline(self) -> 'RAGPipeline':
        """Return the configured RAG pipeline."""
        return self._rag_pipeline

    @abstractmethod
    async def run(self, **kwargs: Any) -> AgentResponse:
        """Execute the agent and return an AgentResponse."""

