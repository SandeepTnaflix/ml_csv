from __future__ import annotations

"""High-level orchestration pipeline for agents."""

from tna_intelligence_core.agents.dataset_intelligence_agent import (
    DatasetIntelligenceAgent,
    DatasetQuery,
)
from tna_intelligence_core.agents.base_agent import AgentContext, AgentResponse


class AnalysisPipeline:
    """Coordinates runs of the dataset intelligence agent."""

    def __init__(self, *, dataset_agent: DatasetIntelligenceAgent) -> None:
        self._dataset_agent = dataset_agent

    async def run_dataset_intelligence(
        self,
        *,
        query: DatasetQuery,
        context: AgentContext,
    ) -> AgentResponse:
        """Execute the dataset intelligence agent with the given query."""
        return await self._dataset_agent.run(query=query, context=context)

