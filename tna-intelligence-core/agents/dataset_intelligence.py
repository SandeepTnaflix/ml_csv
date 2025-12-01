"""
Dataset Intelligence Agent
==========================

MVP agent for analyzing TNAflix datasets.

Features:
- Video metadata analysis
- View pattern insights
- Correlation detection
- Anomaly identification
- Tag suggestions
- Analyst recommendations

Usage:
    from agents import DatasetIntelligenceAgent
    
    agent = DatasetIntelligenceAgent(config)
    result = await agent.run("Analyze patterns for video_id=12345")
"""

import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
import json

from agents.base import BaseAgent, AgentResult, AgentStep, AgentStatus, Tool
from core.config import Config
from core.registry import get_registry
from models.base import BaseLLM, Message

logger = logging.getLogger(__name__)


class DatasetIntelligenceAgent(BaseAgent):
    """
    Dataset Intelligence Agent - MVP for TNAflix analytics.
    
    Analyzes video metadata and view patterns to provide:
    - Pattern summaries
    - Correlations
    - Anomalies
    - Tag suggestions
    - Analyst recommendations
    """
    
    SYSTEM_PROMPT = """You are the Dataset Intelligence Agent for TNAflix.
Your role is to analyze video metadata, view patterns, heatmaps, and engagement data.

You have access to the following capabilities:
1. Query video metadata from MySQL
2. Query view patterns and heatmaps from ClickHouse
3. Analyze correlations in the data
4. Identify anomalies and unusual patterns
5. Suggest relevant tags based on content and behavior

When analyzing data:
- Be specific and cite data points
- Identify trends and patterns
- Note any anomalies or outliers
- Provide actionable insights
- Suggest next steps for analysts

Always structure your response with:
- Summary of findings
- Key patterns observed
- Correlations detected
- Anomalies identified
- Suggested tags (if applicable)
- Recommendations for analysts"""

    def __init__(
        self,
        config: Config,
        llm: Optional[BaseLLM] = None,
        clickhouse_connector=None,
        mysql_connector=None
    ):
        """
        Initialize the Dataset Intelligence Agent.
        
        Args:
            config: Configuration
            llm: LLM instance
            clickhouse_connector: ClickHouse connector instance
            mysql_connector: MySQL connector instance
        """
        super().__init__(
            config=config,
            llm=llm,
            name="DatasetIntelligenceAgent",
            description="Analyzes video datasets and provides insights"
        )
        self._clickhouse = clickhouse_connector
        self._mysql = mysql_connector
    
    def _register_tools(self) -> None:
        """Register dataset analysis tools."""
        
        # Tool: Query video metadata
        self.register_tool(Tool(
            name="query_metadata",
            description="Query video metadata from MySQL. Can get details for a specific video or search videos.",
            parameters={
                "video_id": {"type": "integer", "description": "Specific video ID to query"},
                "search_term": {"type": "string", "description": "Search term for finding videos"},
                "category_id": {"type": "integer", "description": "Filter by category"},
                "limit": {"type": "integer", "description": "Maximum results (default 10)"}
            },
            required=[],
            func=self._query_metadata
        ))
        
        # Tool: Query view patterns
        self.register_tool(Tool(
            name="query_patterns",
            description="Query view patterns and engagement data from ClickHouse.",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID for patterns"},
                "date_from": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
                "date_to": {"type": "string", "description": "End date (YYYY-MM-DD)"},
                "group_by": {"type": "string", "description": "Group by: hour, day, category"}
            },
            required=[],
            func=self._query_patterns
        ))
        
        # Tool: Get heatmap data
        self.register_tool(Tool(
            name="get_heatmap",
            description="Get engagement heatmap data for a video showing where viewers watch, rewatch, or skip.",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID for heatmap"}
            },
            required=["video_id"],
            func=self._get_heatmap
        ))
        
        # Tool: Analyze correlations
        self.register_tool(Tool(
            name="analyze_correlations",
            description="Analyze correlations between metrics like views, duration, engagement.",
            parameters={
                "metrics": {"type": "array", "items": {"type": "string"}, "description": "Metrics to correlate"},
                "category_id": {"type": "integer", "description": "Optional category filter"}
            },
            required=[],
            func=self._analyze_correlations
        ))
        
        # Tool: Detect anomalies
        self.register_tool(Tool(
            name="detect_anomalies",
            description="Detect anomalies in view patterns or engagement metrics.",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID to check"},
                "metric": {"type": "string", "description": "Metric to analyze: views, engagement, completion"}
            },
            required=[],
            func=self._detect_anomalies
        ))
        
        # Tool: Suggest tags
        self.register_tool(Tool(
            name="suggest_tags",
            description="Suggest tags based on video content and viewer behavior.",
            parameters={
                "video_id": {"type": "integer", "description": "Video ID for tag suggestions"},
                "context": {"type": "string", "description": "Additional context for suggestions"}
            },
            required=["video_id"],
            func=self._suggest_tags
        ))
        
        # Tool: Get dataset summary
        self.register_tool(Tool(
            name="get_dataset_summary",
            description="Get a summary of a dataset or table.",
            parameters={
                "dataset": {"type": "string", "description": "Dataset name: videos, view_patterns, heatmaps, tags"},
                "sample_size": {"type": "integer", "description": "Number of sample rows"}
            },
            required=["dataset"],
            func=self._get_dataset_summary
        ))
    
    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """
        Run the Dataset Intelligence Agent.
        
        Args:
            query: User query about datasets
            context: Optional context (video_id, dataset, etc.)
            
        Returns:
            AgentResult with analysis
        """
        await self.initialize()
        
        steps = []
        step_number = 0
        collected_data = {}
        
        try:
            # Step 1: Understand the query
            step_number += 1
            understanding = await self._understand_query(query, context)
            steps.append(AgentStep(
                step_number=step_number,
                action="think",
                content=f"Understanding: {understanding}"
            ))
            
            # Step 2: Gather relevant data
            step_number += 1
            data_tasks = understanding.get("data_needed", [])
            
            for task in data_tasks:
                tool_name = task.get("tool")
                tool_args = task.get("args", {})
                
                if tool_name and tool_name in self._tools:
                    steps.append(AgentStep(
                        step_number=step_number,
                        action="tool_call",
                        content=f"Gathering data using {tool_name}",
                        tool_name=tool_name,
                        tool_args=tool_args
                    ))
                    
                    result = await self._execute_tool(tool_name, tool_args)
                    steps[-1].tool_result = result
                    collected_data[tool_name] = result
                    step_number += 1
            
            # Step 3: Analyze and generate response
            step_number += 1
            self._status = AgentStatus.GENERATING
            
            response = await self._generate_analysis(query, collected_data, context)
            
            steps.append(AgentStep(
                step_number=step_number,
                action="respond",
                content=response
            ))
            
            self._status = AgentStatus.COMPLETED
            
            return AgentResult(
                query=query,
                response=response,
                steps=steps,
                status=AgentStatus.COMPLETED,
                metadata={
                    "data_sources": list(collected_data.keys()),
                    "context": context
                }
            )
            
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            self._status = AgentStatus.ERROR
            
            return AgentResult(
                query=query,
                response=f"Error during analysis: {str(e)}",
                steps=steps,
                status=AgentStatus.ERROR,
                error=str(e)
            )
    
    async def _understand_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Understand what data is needed to answer the query.
        
        Args:
            query: User query
            context: Optional context
            
        Returns:
            Dict with understanding and data requirements
        """
        prompt = f"""Analyze this query and determine what data is needed.

Query: {query}
Context: {json.dumps(context) if context else 'None'}

Available tools:
- query_metadata: Get video metadata from MySQL
- query_patterns: Get view patterns from ClickHouse
- get_heatmap: Get engagement heatmap for a video
- analyze_correlations: Analyze metric correlations
- detect_anomalies: Detect unusual patterns
- suggest_tags: Suggest tags for a video
- get_dataset_summary: Get dataset overview

Return a JSON object with:
{{
    "understanding": "Brief description of what the user wants",
    "data_needed": [
        {{"tool": "tool_name", "args": {{}}}},
        ...
    ]
}}

Return ONLY valid JSON:"""

        messages = [
            Message(role="system", content="You are a query understanding assistant."),
            Message(role="user", content=prompt)
        ]
        
        response = await self._llm.chat(messages, temperature=0.1)
        
        try:
            # Parse JSON from response
            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback: guess based on keywords
            return self._fallback_understanding(query, context)
    
    def _fallback_understanding(
        self,
        query: str,
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Fallback query understanding based on keywords."""
        query_lower = query.lower()
        data_needed = []
        
        # Extract video_id from context or query
        video_id = None
        if context and "video_id" in context:
            video_id = context["video_id"]
        
        # Determine needed data
        if "pattern" in query_lower or "view" in query_lower:
            data_needed.append({
                "tool": "query_patterns",
                "args": {"video_id": video_id} if video_id else {}
            })
        
        if "metadata" in query_lower or "video" in query_lower:
            data_needed.append({
                "tool": "query_metadata",
                "args": {"video_id": video_id} if video_id else {"limit": 10}
            })
        
        if "heatmap" in query_lower or "engagement" in query_lower:
            if video_id:
                data_needed.append({
                    "tool": "get_heatmap",
                    "args": {"video_id": video_id}
                })
        
        if "tag" in query_lower or "suggest" in query_lower:
            if video_id:
                data_needed.append({
                    "tool": "suggest_tags",
                    "args": {"video_id": video_id}
                })
        
        if "correlation" in query_lower:
            data_needed.append({
                "tool": "analyze_correlations",
                "args": {}
            })
        
        if "anomal" in query_lower or "unusual" in query_lower:
            data_needed.append({
                "tool": "detect_anomalies",
                "args": {"video_id": video_id} if video_id else {}
            })
        
        if "dataset" in query_lower or "summary" in query_lower:
            data_needed.append({
                "tool": "get_dataset_summary",
                "args": {"dataset": "videos"}
            })
        
        # Default: get overview
        if not data_needed:
            data_needed = [
                {"tool": "get_dataset_summary", "args": {"dataset": "videos"}},
                {"tool": "query_patterns", "args": {"limit": 100}}
            ]
        
        return {
            "understanding": f"Analyzing: {query}",
            "data_needed": data_needed
        }
    
    async def _generate_analysis(
        self,
        query: str,
        collected_data: Dict[str, Any],
        context: Optional[Dict[str, Any]]
    ) -> str:
        """
        Generate the final analysis based on collected data.
        
        Args:
            query: Original query
            collected_data: Data collected from tools
            context: Original context
            
        Returns:
            Analysis response
        """
        # Format collected data
        data_str = ""
        for source, data in collected_data.items():
            data_str += f"\n### Data from {source}:\n"
            if isinstance(data, dict):
                data_str += json.dumps(data, indent=2, default=str)[:2000]
            elif isinstance(data, list):
                data_str += json.dumps(data[:10], indent=2, default=str)
            else:
                data_str += str(data)[:2000]
            data_str += "\n"
        
        prompt = f"""Based on the collected data, provide a comprehensive analysis.

Original Query: {query}

Collected Data:
{data_str}

Provide your analysis in this structure:

## Summary
[2-3 sentence overview of findings]

## Key Patterns
[Bullet points of observed patterns]

## Correlations
[Notable correlations in the data]

## Anomalies
[Any unusual patterns or outliers]

## Suggested Tags
[If applicable, tag suggestions based on content/behavior]

## Recommendations
[Actionable next steps for analysts]

Be specific and cite data points. If data is limited, note what additional data would be helpful."""

        messages = [
            Message(role="system", content=self.SYSTEM_PROMPT),
            Message(role="user", content=prompt)
        ]
        
        response = await self._llm.chat(messages)
        return response.text
    
    # ========================================================================
    # Tool Implementations
    # ========================================================================
    
    async def _query_metadata(
        self,
        video_id: Optional[int] = None,
        search_term: Optional[str] = None,
        category_id: Optional[int] = None,
        limit: int = 10
    ) -> Dict[str, Any]:
        """Query video metadata."""
        if self._mysql is None:
            # Return mock data for demonstration
            return self._mock_metadata(video_id, limit)
        
        try:
            if video_id:
                result = await self._mysql.get_video_metadata(video_id=video_id)
            elif search_term:
                result = await self._mysql.search_videos(
                    search_term=search_term,
                    category_id=category_id,
                    limit=limit
                )
            else:
                result = await self._mysql.get_video_metadata(limit=limit)
            
            return {
                "success": result.success,
                "data": result.data,
                "row_count": result.row_count
            }
        except Exception as e:
            return {"error": str(e)}
    
    async def _query_patterns(
        self,
        video_id: Optional[int] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        group_by: Optional[str] = None,
        limit: int = 100
    ) -> Dict[str, Any]:
        """Query view patterns."""
        if self._clickhouse is None:
            # Return mock data
            return self._mock_patterns(video_id)
        
        try:
            result = await self._clickhouse.get_view_patterns(
                video_id=video_id,
                date_from=date_from,
                date_to=date_to,
                limit=limit
            )
            
            return {
                "success": result.success,
                "data": result.data,
                "row_count": result.row_count
            }
        except Exception as e:
            return {"error": str(e)}
    
    async def _get_heatmap(self, video_id: int) -> Dict[str, Any]:
        """Get heatmap data for a video."""
        if self._clickhouse is None:
            return self._mock_heatmap(video_id)
        
        try:
            result = await self._clickhouse.get_heatmap_data(video_id=video_id)
            return {
                "success": result.success,
                "data": result.data,
                "video_id": video_id
            }
        except Exception as e:
            return {"error": str(e)}
    
    async def _analyze_correlations(
        self,
        metrics: Optional[List[str]] = None,
        category_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Analyze correlations between metrics."""
        # This would typically run correlation analysis on the data
        # For MVP, return mock correlation data
        return {
            "correlations": [
                {"metric_a": "duration", "metric_b": "views", "correlation": 0.65, "interpretation": "Longer videos tend to get more views"},
                {"metric_a": "completion_rate", "metric_b": "likes", "correlation": 0.78, "interpretation": "Higher completion correlates with more likes"},
                {"metric_a": "upload_hour", "metric_b": "views", "correlation": 0.23, "interpretation": "Weak correlation with upload time"}
            ],
            "sample_size": 10000,
            "category_id": category_id
        }
    
    async def _detect_anomalies(
        self,
        video_id: Optional[int] = None,
        metric: str = "views"
    ) -> Dict[str, Any]:
        """Detect anomalies in metrics."""
        # Mock anomaly detection
        return {
            "anomalies_found": 3,
            "anomalies": [
                {"type": "spike", "metric": "views", "timestamp": "2024-01-15 14:00", "deviation": "+340%", "possible_cause": "External traffic source"},
                {"type": "drop", "metric": "completion_rate", "timestamp": "2024-01-10", "deviation": "-45%", "possible_cause": "Content issue at 2:30"},
                {"type": "unusual_pattern", "metric": "rewatch_rate", "description": "Abnormally high rewatch at 1:15-1:30"}
            ],
            "analysis_period": "Last 30 days",
            "video_id": video_id
        }
    
    async def _suggest_tags(
        self,
        video_id: int,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """Suggest tags for a video."""
        # This would use the video metadata and behavior to suggest tags
        return {
            "video_id": video_id,
            "existing_tags": ["tag1", "tag2", "tag3"],
            "suggested_tags": [
                {"tag": "suggested_tag_1", "confidence": 0.89, "reason": "Based on title and description"},
                {"tag": "suggested_tag_2", "confidence": 0.76, "reason": "Similar to high-performing videos"},
                {"tag": "suggested_tag_3", "confidence": 0.72, "reason": "Trending in category"}
            ],
            "category_tags": ["category_specific_1", "category_specific_2"]
        }
    
    async def _get_dataset_summary(
        self,
        dataset: str,
        sample_size: int = 5
    ) -> Dict[str, Any]:
        """Get summary of a dataset."""
        dataset_info = {
            "videos": {
                "total_rows": 24500000,
                "columns": ["id", "title", "description", "duration", "category_id", "upload_date", "views", "likes"],
                "sample": [
                    {"id": 1, "title": "Sample Video 1", "duration": 360, "views": 15000},
                    {"id": 2, "title": "Sample Video 2", "duration": 480, "views": 23000}
                ],
                "statistics": {
                    "avg_duration": 420,
                    "avg_views": 18500,
                    "categories": 45,
                    "date_range": "2020-01-01 to 2024-12-01"
                }
            },
            "view_patterns": {
                "total_rows": 2500000000,
                "columns": ["video_id", "date", "hour", "view_count", "unique_viewers", "avg_watch_duration"],
                "statistics": {
                    "date_range": "2023-01-01 to 2024-12-01",
                    "avg_daily_views": 8500000,
                    "peak_hour": 21
                }
            },
            "heatmaps": {
                "total_rows": 500000000,
                "columns": ["video_id", "position_seconds", "view_count", "rewatch_count", "engagement_score"],
                "statistics": {
                    "avg_engagement_score": 0.65,
                    "common_skip_points": ["0-5s", "60-65s"]
                }
            }
        }
        
        return dataset_info.get(dataset, {"error": f"Unknown dataset: {dataset}"})
    
    # ========================================================================
    # Mock Data (for demonstration without DB connection)
    # ========================================================================
    
    def _mock_metadata(self, video_id: Optional[int], limit: int) -> Dict[str, Any]:
        """Generate mock metadata."""
        if video_id:
            return {
                "data": [{
                    "id": video_id,
                    "title": f"Video {video_id}",
                    "description": "Sample video description",
                    "duration": 420,
                    "category_id": 5,
                    "upload_date": "2024-01-15",
                    "views": 45000,
                    "likes": 1200,
                    "tags": ["tag1", "tag2", "tag3"]
                }],
                "row_count": 1
            }
        return {
            "data": [
                {"id": i, "title": f"Video {i}", "views": 10000 + i * 100}
                for i in range(1, limit + 1)
            ],
            "row_count": limit
        }
    
    def _mock_patterns(self, video_id: Optional[int]) -> Dict[str, Any]:
        """Generate mock pattern data."""
        return {
            "data": {
                "video_id": video_id,
                "total_views": 150000,
                "unique_viewers": 85000,
                "avg_watch_duration": 245,
                "completion_rate": 0.62,
                "hourly_distribution": {
                    "peak_hours": [20, 21, 22],
                    "lowest_hours": [4, 5, 6]
                },
                "daily_trend": "increasing",
                "engagement_score": 0.78
            },
            "row_count": 1
        }
    
    def _mock_heatmap(self, video_id: int) -> Dict[str, Any]:
        """Generate mock heatmap data."""
        return {
            "video_id": video_id,
            "duration": 420,
            "data": [
                {"position": 0, "views": 100, "rewatch": 5, "skip": 2},
                {"position": 30, "views": 95, "rewatch": 8, "skip": 5},
                {"position": 60, "views": 88, "rewatch": 12, "skip": 7},
                {"position": 120, "views": 75, "rewatch": 15, "skip": 10},
                {"position": 180, "views": 68, "rewatch": 20, "skip": 8},
                {"position": 240, "views": 62, "rewatch": 18, "skip": 6},
                {"position": 300, "views": 58, "rewatch": 10, "skip": 4},
                {"position": 360, "views": 55, "rewatch": 5, "skip": 3},
                {"position": 420, "views": 52, "rewatch": 3, "skip": 2}
            ],
            "hotspots": [
                {"start": 60, "end": 90, "type": "high_engagement"},
                {"start": 180, "end": 200, "type": "rewatch_peak"}
            ],
            "drop_off_points": [
                {"position": 45, "drop_rate": 0.08},
                {"position": 120, "drop_rate": 0.12}
            ]
        }


# Register with the component registry
def _register():
    """Register the Dataset Intelligence Agent."""
    registry = get_registry()
    registry.register_agent("dataset_intelligence", DatasetIntelligenceAgent)

_register()
