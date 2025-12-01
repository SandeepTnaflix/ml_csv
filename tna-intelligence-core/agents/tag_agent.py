"""
Tag Suggestion Agent
====================

Agent specialized in tag suggestion and management.

Features:
- Content-based tag suggestions
- Behavior-based tag inference
- Tag quality assessment
- Synonym detection
"""

import logging
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent, AgentResult, AgentStep, AgentStatus, Tool
from core.config import Config
from core.registry import get_registry
from models.base import BaseLLM

logger = logging.getLogger(__name__)


class TagSuggestionAgent(BaseAgent):
    """
    Tag suggestion agent.
    
    Specializes in generating relevant tag suggestions for videos.
    """
    
    SYSTEM_PROMPT = """You are a Tag Suggestion Agent for TNAflix.
Your role is to suggest relevant, high-quality tags for videos.

Consider:
- Video title and description
- Category context
- Similar high-performing videos
- Viewer behavior patterns
- Trending tags in the category

Provide confident, relevant tag suggestions with reasoning."""

    def __init__(
        self,
        config: Config,
        llm: Optional[BaseLLM] = None,
        mysql_connector=None
    ):
        """Initialize the Tag Suggestion Agent."""
        super().__init__(
            config=config,
            llm=llm,
            name="TagSuggestionAgent",
            description="Suggests tags for videos"
        )
        self._mysql = mysql_connector
    
    def _register_tools(self) -> None:
        """Register tag suggestion tools."""
        self.register_tool(Tool(
            name="get_existing_tags",
            description="Get existing tags for a video",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"}
            },
            required=["video_id"],
            func=self._get_existing_tags
        ))
        
        self.register_tool(Tool(
            name="get_category_tags",
            description="Get popular tags in a category",
            parameters={
                "category_id": {"type": "integer", "description": "Category ID"}
            },
            required=["category_id"],
            func=self._get_category_tags
        ))
        
        self.register_tool(Tool(
            name="get_similar_video_tags",
            description="Get tags from similar videos",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"}
            },
            required=["video_id"],
            func=self._get_similar_video_tags
        ))
        
        self.register_tool(Tool(
            name="generate_suggestions",
            description="Generate tag suggestions",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID"},
                "title": {"type": "string", "description": "Video title"},
                "description": {"type": "string", "description": "Video description"}
            },
            required=["video_id"],
            func=self._generate_suggestions
        ))
    
    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """Run the Tag Suggestion Agent."""
        await self.initialize()
        
        steps = []
        video_id = context.get("video_id") if context else None
        
        if not video_id:
            return AgentResult(
                query=query,
                response="Please provide a video_id for tag suggestions.",
                steps=[],
                status=AgentStatus.COMPLETED
            )
        
        try:
            # Get existing tags
            existing = await self._get_existing_tags(video_id)
            steps.append(AgentStep(
                step_number=1,
                action="tool_call",
                content="Got existing tags",
                tool_name="get_existing_tags",
                tool_result=existing
            ))
            
            # Get similar video tags
            similar = await self._get_similar_video_tags(video_id)
            steps.append(AgentStep(
                step_number=2,
                action="tool_call",
                content="Got similar video tags",
                tool_name="get_similar_video_tags",
                tool_result=similar
            ))
            
            # Generate suggestions
            suggestions = await self._generate_suggestions(video_id=video_id)
            steps.append(AgentStep(
                step_number=3,
                action="tool_call",
                content="Generated suggestions",
                tool_name="generate_suggestions",
                tool_result=suggestions
            ))
            
            # Generate response
            response = await self._generate_analysis(query, steps, context)
            
            steps.append(AgentStep(
                step_number=4,
                action="respond",
                content=response
            ))
            
            return AgentResult(
                query=query,
                response=response,
                steps=steps,
                status=AgentStatus.COMPLETED,
                metadata={
                    "video_id": video_id,
                    "suggestion_count": len(suggestions.get("suggestions", []))
                }
            )
            
        except Exception as e:
            logger.error(f"Tag agent failed: {e}")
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
        """Generate tag suggestion analysis."""
        from models.base import Message
        
        data_summary = ""
        for step in steps:
            if step.tool_result:
                data_summary += f"\n{step.tool_name}: {step.tool_result}\n"
        
        prompt = f"""Based on the collected data, provide tag suggestions.

Query: {query}
Data: {data_summary}

Provide:
- Recommended tags with confidence scores
- Reasoning for each suggestion
- Tags to avoid or remove
- Priority order for implementation"""

        messages = [
            Message(role="system", content=self.SYSTEM_PROMPT),
            Message(role="user", content=prompt)
        ]
        
        response = await self._llm.chat(messages)
        return response.text
    
    async def _get_existing_tags(self, video_id: int) -> Dict[str, Any]:
        """Get existing tags for a video."""
        if self._mysql:
            result = await self._mysql.get_video_tags(video_id)
            return {"tags": result.data}
        
        return {
            "video_id": video_id,
            "tags": [
                {"name": "existing_tag_1", "weight": 1.0},
                {"name": "existing_tag_2", "weight": 0.8},
                {"name": "existing_tag_3", "weight": 0.6}
            ]
        }
    
    async def _get_category_tags(self, category_id: int) -> Dict[str, Any]:
        """Get popular tags in a category."""
        return {
            "category_id": category_id,
            "popular_tags": [
                {"name": "category_popular_1", "usage_count": 15000},
                {"name": "category_popular_2", "usage_count": 12000},
                {"name": "category_popular_3", "usage_count": 9500},
                {"name": "category_popular_4", "usage_count": 8000},
                {"name": "category_popular_5", "usage_count": 7200}
            ],
            "trending_tags": [
                {"name": "trending_1", "growth_rate": 0.45},
                {"name": "trending_2", "growth_rate": 0.32}
            ]
        }
    
    async def _get_similar_video_tags(self, video_id: int) -> Dict[str, Any]:
        """Get tags from similar videos."""
        return {
            "video_id": video_id,
            "similar_videos_count": 10,
            "common_tags": [
                {"name": "common_tag_1", "frequency": 8},
                {"name": "common_tag_2", "frequency": 7},
                {"name": "common_tag_3", "frequency": 6},
                {"name": "common_tag_4", "frequency": 5}
            ]
        }
    
    async def _generate_suggestions(
        self,
        video_id: int,
        title: Optional[str] = None,
        description: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate tag suggestions."""
        return {
            "video_id": video_id,
            "suggestions": [
                {
                    "tag": "suggested_tag_1",
                    "confidence": 0.92,
                    "source": "content_analysis",
                    "reason": "Strong match with title keywords"
                },
                {
                    "tag": "suggested_tag_2",
                    "confidence": 0.85,
                    "source": "similar_videos",
                    "reason": "Common in similar high-performing videos"
                },
                {
                    "tag": "suggested_tag_3",
                    "confidence": 0.78,
                    "source": "category_trending",
                    "reason": "Currently trending in category"
                },
                {
                    "tag": "suggested_tag_4",
                    "confidence": 0.72,
                    "source": "behavior_analysis",
                    "reason": "Users searching this term find similar content"
                }
            ]
        }


# Register with the component registry
def _register():
    registry = get_registry()
    registry.register_agent("tag_suggestion", TagSuggestionAgent)

_register()
