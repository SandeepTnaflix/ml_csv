"""
Dataset Intelligence Agent - MVP Agent

Analyzes videos and datasets, provides insights, suggests tags, identifies
patterns and anomalies.

This is the first working agent for the TNA Intelligence Core.
"""

from typing import Dict, Any, Optional, List
import json

from .base_agent import BaseAgent, create_tool_schema
from models import BaseModel
from connectors import MySQLConnector, ClickHouseConnector
from rag import Retriever


class DatasetIntelligenceAgent(BaseAgent):
    """
    Dataset Intelligence Agent.
    
    Capabilities:
    - Analyze video metadata
    - Identify view patterns
    - Process heatmap data
    - Detect anomalies
    - Suggest relevant tags
    - Provide actionable insights
    
    Tools:
    - query_video_metadata: Get video info from MySQL
    - query_view_patterns: Get view analytics from ClickHouse
    - query_heatmap_data: Get interaction heatmaps
    - analyze_correlations: Statistical analysis
    - suggest_tags: ML-based tag suggestions
    """
    
    def __init__(
        self,
        model: BaseModel,
        config: Dict[str, Any],
        mysql_connector: MySQLConnector,
        clickhouse_connector: ClickHouseConnector,
        retriever: Optional[Retriever] = None
    ):
        """
        Initialize Dataset Intelligence Agent.
        
        Args:
            model: Language model
            config: Agent configuration
            mysql_connector: MySQL connector for metadata
            clickhouse_connector: ClickHouse connector for analytics
            retriever: Optional RAG retriever for context
        """
        self.mysql = mysql_connector
        self.clickhouse = clickhouse_connector
        self.retriever = retriever
        
        super().__init__(
            name="dataset_intelligence",
            model=model,
            config=config
        )
    
    def _default_system_prompt(self) -> str:
        """Get system prompt for dataset intelligence."""
        return """You are a Dataset Intelligence Agent for TNAflix, an expert at analyzing video metadata, view patterns, and user interactions.

Your capabilities:
1. Query and analyze video metadata from the database
2. Analyze view patterns and trends over time
3. Interpret heatmap data (user interaction patterns)
4. Identify anomalies and outliers
5. Suggest relevant tags based on content and patterns
6. Provide actionable insights for content optimization

When analyzing data:
- Be thorough and data-driven
- Identify both obvious and subtle patterns
- Highlight anomalies and their potential causes
- Suggest actionable recommendations
- Provide confidence scores for suggestions

Available tools:
- query_video_metadata: Get video information from MySQL
- query_view_patterns: Get view analytics from ClickHouse
- query_heatmap_data: Get user interaction heatmaps
- analyze_correlations: Perform statistical analysis
- suggest_tags: Generate tag suggestions

Always use tools to gather data before making conclusions. Combine multiple data sources for comprehensive analysis."""
    
    def _register_tools(self) -> None:
        """Register agent tools."""
        
        # Tool 1: Query video metadata
        self.register_tool(
            name="query_video_metadata",
            description="Query video metadata from MySQL database. Returns video information including title, description, tags, upload date, duration, etc.",
            parameters=create_tool_schema(
                name="query_video_metadata",
                description="Parameters for querying video metadata",
                properties={
                    "video_id": {
                        "type": "integer",
                        "description": "Video ID to query"
                    }
                },
                required=["video_id"]
            ),
            function=self._query_video_metadata
        )
        
        # Tool 2: Query view patterns
        self.register_tool(
            name="query_view_patterns",
            description="Query view patterns and analytics from ClickHouse. Returns time-series data of views, engagement metrics, and trends.",
            parameters=create_tool_schema(
                name="query_view_patterns",
                description="Parameters for querying view patterns",
                properties={
                    "video_id": {
                        "type": "integer",
                        "description": "Video ID to analyze"
                    },
                    "timerange": {
                        "type": "string",
                        "description": "Time range to analyze (e.g., '7d', '30d', '90d', 'all')",
                        "default": "30d"
                    }
                },
                required=["video_id"]
            ),
            function=self._query_view_patterns
        )
        
        # Tool 3: Query heatmap data
        self.register_tool(
            name="query_heatmap_data",
            description="Query user interaction heatmap data from ClickHouse. Shows where users engage most with the video.",
            parameters=create_tool_schema(
                name="query_heatmap_data",
                description="Parameters for querying heatmap data",
                properties={
                    "video_id": {
                        "type": "integer",
                        "description": "Video ID to analyze"
                    }
                },
                required=["video_id"]
            ),
            function=self._query_heatmap_data
        )
        
        # Tool 4: Analyze correlations
        self.register_tool(
            name="analyze_correlations",
            description="Perform statistical analysis to find correlations in the data. Identifies relationships between metrics.",
            parameters=create_tool_schema(
                name="analyze_correlations",
                description="Parameters for correlation analysis",
                properties={
                    "data": {
                        "type": "object",
                        "description": "Data to analyze (from previous tool calls)"
                    },
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Metrics to correlate (e.g., ['views', 'engagement', 'retention'])"
                    }
                },
                required=["data"]
            ),
            function=self._analyze_correlations
        )
        
        # Tool 5: Suggest tags
        self.register_tool(
            name="suggest_tags",
            description="Generate tag suggestions based on video content, patterns, and similar videos.",
            parameters=create_tool_schema(
                name="suggest_tags",
                description="Parameters for tag suggestion",
                properties={
                    "video_id": {
                        "type": "integer",
                        "description": "Video ID"
                    },
                    "context": {
                        "type": "object",
                        "description": "Additional context from analysis"
                    },
                    "max_suggestions": {
                        "type": "integer",
                        "description": "Maximum number of tag suggestions",
                        "default": 10
                    }
                },
                required=["video_id"]
            ),
            function=self._suggest_tags
        )
    
    # Tool implementations
    
    async def _query_video_metadata(self, video_id: int) -> Dict[str, Any]:
        """Query video metadata from MySQL."""
        try:
            query = """
            SELECT 
                video_id,
                title,
                description,
                duration,
                upload_date,
                category,
                tags,
                views_count,
                rating,
                status
            FROM videos
            WHERE video_id = %s
            """
            
            result = await self.mysql.fetch_one(query, (video_id,))
            
            if not result:
                return {"error": f"Video {video_id} not found"}
            
            return dict(result)
            
        except Exception as e:
            return {"error": f"Failed to query metadata: {str(e)}"}
    
    async def _query_view_patterns(
        self,
        video_id: int,
        timerange: str = "30d"
    ) -> Dict[str, Any]:
        """Query view patterns from ClickHouse."""
        try:
            # Parse timerange
            days = self._parse_timerange(timerange)
            
            query = f"""
            SELECT 
                toDate(timestamp) as date,
                count(*) as views,
                avg(watch_time) as avg_watch_time,
                avg(engagement_score) as avg_engagement,
                countIf(completed = 1) as completions
            FROM video_views
            WHERE video_id = {video_id}
                AND timestamp >= now() - INTERVAL {days} DAY
            GROUP BY date
            ORDER BY date
            """
            
            results = await self.clickhouse.execute_dict(query)
            
            if not results:
                return {
                    "video_id": video_id,
                    "timerange": timerange,
                    "data": [],
                    "message": "No view data found"
                }
            
            # Calculate aggregates
            total_views = sum(r['views'] for r in results)
            avg_watch_time = sum(r['avg_watch_time'] for r in results) / len(results)
            avg_engagement = sum(r['avg_engagement'] for r in results) / len(results)
            completion_rate = sum(r['completions'] for r in results) / total_views if total_views > 0 else 0
            
            return {
                "video_id": video_id,
                "timerange": timerange,
                "summary": {
                    "total_views": total_views,
                    "avg_watch_time": avg_watch_time,
                    "avg_engagement": avg_engagement,
                    "completion_rate": completion_rate
                },
                "daily_data": results
            }
            
        except Exception as e:
            return {"error": f"Failed to query view patterns: {str(e)}"}
    
    async def _query_heatmap_data(self, video_id: int) -> Dict[str, Any]:
        """Query heatmap data from ClickHouse."""
        try:
            query = f"""
            SELECT 
                floor(position / 10) * 10 as time_bucket,
                count(*) as interactions,
                avg(interaction_intensity) as avg_intensity,
                groupArray(interaction_type) as interaction_types
            FROM video_interactions
            WHERE video_id = {video_id}
            GROUP BY time_bucket
            ORDER BY time_bucket
            """
            
            results = await self.clickhouse.execute_dict(query)
            
            if not results:
                return {
                    "video_id": video_id,
                    "heatmap": [],
                    "message": "No heatmap data available"
                }
            
            # Find hot spots (high interaction areas)
            hot_spots = [
                r for r in results 
                if r['interactions'] > sum(x['interactions'] for x in results) / len(results) * 1.5
            ]
            
            return {
                "video_id": video_id,
                "heatmap": results,
                "hot_spots": hot_spots,
                "total_interactions": sum(r['interactions'] for r in results)
            }
            
        except Exception as e:
            return {"error": f"Failed to query heatmap: {str(e)}"}
    
    async def _analyze_correlations(
        self,
        data: Dict[str, Any],
        metrics: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Analyze correlations in data."""
        try:
            # Simple correlation analysis
            # In production, use numpy/scipy for proper statistical analysis
            
            correlations = {}
            insights = []
            
            # Example: Analyze view patterns if available
            if 'daily_data' in data:
                daily_data = data['daily_data']
                
                # Check for trends
                if len(daily_data) >= 7:
                    recent_views = sum(d['views'] for d in daily_data[-7:])
                    earlier_views = sum(d['views'] for d in daily_data[:7])
                    
                    if recent_views > earlier_views * 1.2:
                        insights.append("Views are trending upward (20%+ increase)")
                    elif recent_views < earlier_views * 0.8:
                        insights.append("Views are trending downward (20%+ decrease)")
                    else:
                        insights.append("Views are stable")
                
                # Check engagement vs completion correlation
                avg_engagement = data['summary'].get('avg_engagement', 0)
                completion_rate = data['summary'].get('completion_rate', 0)
                
                if avg_engagement > 0.7 and completion_rate > 0.7:
                    insights.append("High engagement strongly correlates with completion rate")
                elif avg_engagement > 0.7 and completion_rate < 0.5:
                    insights.append("High engagement but low completion - possible content length issue")
            
            return {
                "correlations": correlations,
                "insights": insights,
                "anomalies": []  # Would be detected here in production
            }
            
        except Exception as e:
            return {"error": f"Analysis failed: {str(e)}"}
    
    async def _suggest_tags(
        self,
        video_id: int,
        context: Optional[Dict[str, Any]] = None,
        max_suggestions: int = 10
    ) -> Dict[str, Any]:
        """Suggest tags for video."""
        try:
            # Get video metadata first
            metadata = await self._query_video_metadata(video_id)
            
            if 'error' in metadata:
                return metadata
            
            # Existing tags
            existing_tags = metadata.get('tags', '').split(',') if metadata.get('tags') else []
            existing_tags = [t.strip() for t in existing_tags if t.strip()]
            
            # Simple tag suggestion logic
            # In production, use ML model + RAG for better suggestions
            suggestions = []
            
            # Category-based suggestions
            category = metadata.get('category', '')
            if category:
                suggestions.append({
                    "tag": category.lower(),
                    "confidence": 0.9,
                    "reason": "Based on video category"
                })
            
            # Duration-based suggestions
            duration = metadata.get('duration', 0)
            if duration > 0:
                if duration < 300:  # 5 minutes
                    suggestions.append({
                        "tag": "short",
                        "confidence": 0.8,
                        "reason": "Video is under 5 minutes"
                    })
                elif duration > 1800:  # 30 minutes
                    suggestions.append({
                        "tag": "long-form",
                        "confidence": 0.8,
                        "reason": "Video is over 30 minutes"
                    })
            
            # Context-based suggestions
            if context and 'summary' in context:
                if context['summary'].get('completion_rate', 0) > 0.8:
                    suggestions.append({
                        "tag": "highly-engaging",
                        "confidence": 0.85,
                        "reason": "High completion rate (>80%)"
                    })
            
            # Use RAG if available for similar video tags
            if self.retriever:
                # Would retrieve similar videos and their tags here
                pass
            
            # Filter out existing tags
            suggestions = [
                s for s in suggestions 
                if s['tag'] not in existing_tags
            ][:max_suggestions]
            
            return {
                "video_id": video_id,
                "existing_tags": existing_tags,
                "suggestions": suggestions,
                "total_suggestions": len(suggestions)
            }
            
        except Exception as e:
            return {"error": f"Tag suggestion failed: {str(e)}"}
    
    def _parse_timerange(self, timerange: str) -> int:
        """Parse timerange string to days."""
        timerange = timerange.lower()
        
        if timerange == 'all':
            return 365 * 10  # 10 years
        elif timerange.endswith('d'):
            return int(timerange[:-1])
        elif timerange.endswith('w'):
            return int(timerange[:-1]) * 7
        elif timerange.endswith('m'):
            return int(timerange[:-1]) * 30
        elif timerange.endswith('y'):
            return int(timerange[:-1]) * 365
        else:
            return 30  # Default to 30 days


async def create_dataset_intelligence_agent(
    model: BaseModel,
    config: Dict[str, Any],
    mysql_connector: MySQLConnector,
    clickhouse_connector: ClickHouseConnector,
    retriever: Optional[Retriever] = None
) -> DatasetIntelligenceAgent:
    """
    Create Dataset Intelligence Agent.
    
    Args:
        model: Language model
        config: Agent configuration
        mysql_connector: MySQL connector
        clickhouse_connector: ClickHouse connector
        retriever: Optional RAG retriever
        
    Returns:
        Configured DatasetIntelligenceAgent
    """
    return DatasetIntelligenceAgent(
        model=model,
        config=config,
        mysql_connector=mysql_connector,
        clickhouse_connector=clickhouse_connector,
        retriever=retriever
    )
