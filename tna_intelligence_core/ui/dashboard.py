from __future__ import annotations

"""Placeholder UI wrapper for analysts."""

from dataclasses import dataclass
from typing import Any

from tna_intelligence_core.agents.dataset_intelligence_agent import DatasetQuery


@dataclass
class DashboardViewModel:
    """Simple view-model powering the analyst UI."""

    summary: str
    correlations: list[str]
    anomalies: list[str]
    suggested_tags: list[str]
    next_steps: list[str]


class DashboardRenderer:
    """Render dataset intelligence results for analysts."""

    def render(self, payload: DashboardViewModel) -> str:
        """Return a text-based rendering until a real UI exists."""
        return (
            f"Summary: {payload.summary}
"
            f"Correlations: {', '.join(payload.correlations)}
"
            f"Anomalies: {', '.join(payload.anomalies)}
"
            f"Suggested tags: {', '.join(payload.suggested_tags)}
"
            f"Next steps: {', '.join(payload.next_steps)}"
        )

    def build_view_model(self, response: Any) -> DashboardViewModel:
        """Map an AgentResponse into a DashboardViewModel."""
        return DashboardViewModel(
            summary=response.summary,
            correlations=response.correlations,
            anomalies=response.anomalies,
            suggested_tags=response.suggested_tags,
            next_steps=response.next_steps,
        )

