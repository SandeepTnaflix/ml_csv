"""
Metadata Agent
==============

Agent specialized in video metadata analysis.

Features:
- Metadata quality assessment
- Missing field detection
- Category recommendations
- Metadata enrichment suggestions
"""

import logging
from typing import Any, Dict, Optional

from agents.base import BaseAgent, AgentResult, AgentStep, AgentStatus, Tool
from core.config import Config
from core.registry import get_registry
from models.base import BaseLLM

logger = logging.getLogger(__name__)


class MetadataAgent(BaseAgent):
    """
    Metadata analysis agent.
    
    Specializes in analyzing and improving video metadata.
    """
    
    SYSTEM_PROMPT = """You are a Metadata Analysis Agent for TNAflix.
Your role is to analyze video metadata quality and provide recommendations.

Focus on:
- Title quality and SEO optimization
- Description completeness
- Category accuracy
- Tag relevance and coverage
- Missing or incomplete fields

Provide actionable recommendations for metadata improvement."""

    def __init__(
        self,
        config: Config,
        llm: Optional[BaseLLM] = None,
        mysql_connector=None
    ):
        """Initialize the Metadata Agent."""
        super().__init__(
            config=config,
            llm=llm,
            name="MetadataAgent",
            description="Analyzes video metadata quality"
        )
        self._mysql = mysql_connector
    
    def _register_tools(self) -> None:
        """Register metadata analysis tools."""
        self.register_tool(Tool(
            name="get_metadata",
            description="Get video metadata",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"}
            },
            required=["video_id"],
            func=self._get_metadata
        ))
        
        self.register_tool(Tool(
            name="check_quality",
            description="Check metadata quality score",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"}
            },
            required=["video_id"],
            func=self._check_quality
        ))
        
        self.register_tool(Tool(
            name="suggest_improvements",
            description="Suggest metadata improvements",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"}
            },
            required=["video_id"],
            func=self._suggest_improvements
        ))
    
    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """Run the Metadata Agent."""
        await self.initialize()
        
        steps = []
        video_id = context.get("video_id") if context else None
        
        try:
            # Get metadata
            if video_id:
                metadata = await self._get_metadata(video_id)
                steps.append(AgentStep(
                    step_number=1,
                    action="tool_call",
                    content="Retrieved metadata",
                    tool_name="get_metadata",
                    tool_result=metadata
                ))
                
                # Check quality
                quality = await self._check_quality(video_id)
                steps.append(AgentStep(
                    step_number=2,
                    action="tool_call",
                    content="Checked quality",
                    tool_name="check_quality",
                    tool_result=quality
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
            logger.error(f"Metadata agent failed: {e}")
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
        """Generate metadata analysis."""
        from models.base import Message
        
        # Collect data from steps
        data_summary = ""
        for step in steps:
            if step.tool_result:
                data_summary += f"\n{step.tool_name}: {step.tool_result}\n"
        
        prompt = f"""Analyze the following metadata and answer the query.

Query: {query}
Data: {data_summary}

Provide analysis with:
- Metadata quality assessment
- Missing or incomplete fields
- Improvement recommendations"""

        messages = [
            Message(role="system", content=self.SYSTEM_PROMPT),
            Message(role="user", content=prompt)
        ]
        
        response = await self._llm.chat(messages)
        return response.text
    
    async def _get_metadata(self, video_id: int) -> Dict[str, Any]:
        """Get video metadata."""
        if self._mysql:
            result = await self._mysql.get_video_metadata(video_id=video_id)
            return result.data[0] if result.data else {}
        
        return {
            "id": video_id,
            "title": f"Sample Video {video_id}",
            "description": "Sample description",
            "duration": 360,
            "category_id": 5,
            "tags": ["tag1", "tag2"]
        }
    
    async def _check_quality(self, video_id: int) -> Dict[str, Any]:
        """Check metadata quality."""
        return {
            "video_id": video_id,
            "overall_score": 75,
            "breakdown": {
                "title": {"score": 85, "issues": []},
                "description": {"score": 60, "issues": ["Too short", "Missing keywords"]},
                "tags": {"score": 70, "issues": ["Only 3 tags, recommend 5-10"]},
                "category": {"score": 90, "issues": []}
            }
        }
    
    async def _suggest_improvements(self, video_id: int) -> Dict[str, Any]:
        """Suggest metadata improvements."""
        return {
            "video_id": video_id,
            "suggestions": [
                {"field": "description", "suggestion": "Add 2-3 more sentences with relevant keywords"},
                {"field": "tags", "suggestion": "Add tags: suggested_tag_1, suggested_tag_2"},
                {"field": "title", "suggestion": "Consider adding category prefix"}
            ]
        }


# Register with the component registry
def _register():
    registry = get_registry()
    registry.register_agent("metadata", MetadataAgent)

_register()
