"""
Pattern Agent
=============

Agent specialized in view pattern analysis.

Features:
- View trend analysis
- Engagement patterns
- Peak time identification
- Behavioral insights
"""

import logging
from typing import Any, Dict, Optional

from agents.base import BaseAgent, AgentResult, AgentStep, AgentStatus, Tool
from core.config import Config
from core.registry import get_registry
from models.base import BaseLLM

logger = logging.getLogger(__name__)


class PatternAgent(BaseAgent):
    """
    View pattern analysis agent.
    
    Specializes in analyzing viewer behavior and engagement patterns.
    """
    
    SYSTEM_PROMPT = """You are a Pattern Analysis Agent for TNAflix.
Your role is to analyze view patterns, engagement data, and viewer behavior.

Focus on:
- View trends over time
- Peak viewing hours
- Engagement patterns
- Viewer retention
- Seasonal variations

Provide data-driven insights about viewer behavior."""

    def __init__(
        self,
        config: Config,
        llm: Optional[BaseLLM] = None,
        clickhouse_connector=None
    ):
        """Initialize the Pattern Agent."""
        super().__init__(
            config=config,
            llm=llm,
            name="PatternAgent",
            description="Analyzes view patterns and engagement"
        )
        self._clickhouse = clickhouse_connector
    
    def _register_tools(self) -> None:
        """Register pattern analysis tools."""
        self.register_tool(Tool(
            name="get_view_trends",
            description="Get view trends over time",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"},
                "period": {"type": "string", "description": "Period: day, week, month"}
            },
            required=[],
            func=self._get_view_trends
        ))
        
        self.register_tool(Tool(
            name="get_peak_times",
            description="Get peak viewing times",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"},
                "category_id": {"type": "integer", "description": "Category ID"}
            },
            required=[],
            func=self._get_peak_times
        ))
        
        self.register_tool(Tool(
            name="get_engagement_metrics",
            description="Get engagement metrics",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"}
            },
            required=["video_id"],
            func=self._get_engagement_metrics
        ))
    
    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """Run the Pattern Agent."""
        await self.initialize()
        
        steps = []
        video_id = context.get("video_id") if context else None
        
        try:
            # Gather pattern data
            trends = await self._get_view_trends(video_id=video_id)
            steps.append(AgentStep(
                step_number=1,
                action="tool_call",
                content="Got view trends",
                tool_name="get_view_trends",
                tool_result=trends
            ))
            
            peaks = await self._get_peak_times(video_id=video_id)
            steps.append(AgentStep(
                step_number=2,
                action="tool_call",
                content="Got peak times",
                tool_name="get_peak_times",
                tool_result=peaks
            ))
            
            if video_id:
                engagement = await self._get_engagement_metrics(video_id)
                steps.append(AgentStep(
                    step_number=3,
                    action="tool_call",
                    content="Got engagement metrics",
                    tool_name="get_engagement_metrics",
                    tool_result=engagement
                ))
            
            # Generate analysis
            response = await self._generate_analysis(query, steps, context)
            
            steps.append(AgentStep(
                step_number=len(steps) + 1,
                action="respond",
                content=response
            ))
            
            return AgentResult(
                query=query,
                response=response,
                steps=steps,
                status=AgentStatus.COMPLETED
            )
            
        except Exception as e:
            logger.error(f"Pattern agent failed: {e}")
            return AgentResult(
                query=query,
                response=f"Error: {str(e)}",
                steps=steps,
                status=AgentStatus.ERROR,
                error=str(e)
            )
    
    async def _generate_analysis(
        self,
        query: str,
        steps: list,
        context: Optional[Dict]
    ) -> str:
        """Generate pattern analysis."""
        from models.base import Message
        
        data_summary = ""
        for step in steps:
            if step.tool_result:
                data_summary += f"\n{step.tool_name}: {step.tool_result}\n"
        
        prompt = f"""Analyze the following view pattern data.

Query: {query}
Data: {data_summary}

Provide analysis with:
- Trend summary
- Peak times and patterns
- Engagement insights
- Recommendations"""

        messages = [
            Message(role="system", content=self.SYSTEM_PROMPT),
            Message(role="user", content=prompt)
        ]
        
        response = await self._llm.chat(messages)
        return response.text
    
    async def _get_view_trends(
        self,
        video_id: Optional[int] = None,
        period: str = "week"
    ) -> Dict[str, Any]:
        """Get view trends."""
        if self._clickhouse:
            result = await self._clickhouse.get_view_patterns(video_id=video_id)
            return {"data": result.data}
        
        return {
            "trend": "increasing",
            "growth_rate": 0.15,
            "period": period,
            "data_points": [
                {"date": "2024-01-01", "views": 10000},
                {"date": "2024-01-02", "views": 11500},
                {"date": "2024-01-03", "views": 10800},
                {"date": "2024-01-04", "views": 12000},
                {"date": "2024-01-05", "views": 13500}
            ]
        }
    
    async def _get_peak_times(
        self,
        video_id: Optional[int] = None,
        category_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Get peak viewing times."""
        return {
            "peak_hours": [20, 21, 22],
            "peak_days": ["Friday", "Saturday", "Sunday"],
            "distribution": {
                "morning": 0.12,
                "afternoon": 0.25,
                "evening": 0.45,
                "night": 0.18
            }
        }
    
    async def _get_engagement_metrics(self, video_id: int) -> Dict[str, Any]:
        """Get engagement metrics."""
        return {
            "video_id": video_id,
            "avg_watch_time": 245,
            "completion_rate": 0.62,
            "like_rate": 0.08,
            "engagement_score": 0.78,
            "retention_curve": [100, 92, 85, 78, 72, 68, 65, 62]
        }


# Register with the component registry
def _register():
    registry = get_registry()
    registry.register_agent("pattern", PatternAgent)

_register()
