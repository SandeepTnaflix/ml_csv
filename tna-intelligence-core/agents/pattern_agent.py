"""
Pattern Agent: Analyzes view patterns and heatmaps from ClickHouse.
"""

from typing import Any, Dict, Optional
from .base import AgentInterface
from connectors.clickhouse_connector import ClickHouseConnector


class PatternAgent(AgentInterface):
    """
    Agent specialized in analyzing view patterns and heatmaps.
    """
    
    def __init__(self, model, clickhouse_connector: ClickHouseConnector = None):
        """
        Initialize pattern agent.
        
        Args:
            model: Model interface
            clickhouse_connector: ClickHouse connector instance
        """
        super().__init__(model)
        self.clickhouse = clickhouse_connector or ClickHouseConnector()
        self._connected = False
    
    async def _ensure_connected(self):
        """Ensure ClickHouse connection is established."""
        if not self._connected:
            await self.clickhouse.connect()
            self._connected = True
    
    async def execute(
        self,
        input_data: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute pattern analysis.
        
        Args:
            input_data: Must contain 'video_id' or 'dataset_name'
            **kwargs: Additional parameters (e.g., time_range)
            
        Returns:
            Dictionary with patterns and analysis
        """
        await self._ensure_connected()
        
        video_id = input_data.get('video_id')
        dataset_name = input_data.get('dataset_name')
        time_range = kwargs.get('time_range')
        
        if not video_id and not dataset_name:
            raise ValueError("Either video_id or dataset_name is required")
        
        # Get view patterns
        if video_id:
            patterns = await self.clickhouse.get_view_patterns(
                video_id=video_id,
                time_range=time_range
            )
            heatmap = await self.clickhouse.get_heatmap_data(video_id)
        else:
            # For dataset-level analysis, we'd query aggregated data
            patterns = []
            heatmap = []
        
        # Generate analysis using model
        prompt = f"""
        Analyze the following view patterns and heatmap data:
        
        View Patterns (sample of {len(patterns)} records):
        {self._format_patterns(patterns[:10])}
        
        Heatmap Data:
        {self._format_heatmap(heatmap)}
        
        Provide:
        1. Key patterns and trends
        2. Notable correlations
        3. Anomalies or outliers
        4. Insights for analysts
        """
        
        response = await self.model.generate(
            prompt=prompt,
            system_prompt="You are a data pattern analyst. Identify trends, correlations, and anomalies.",
            temperature=0.3
        )
        
        return {
            "success": True,
            "video_id": video_id,
            "dataset_name": dataset_name,
            "pattern_count": len(patterns),
            "patterns": patterns[:100],  # Limit response size
            "heatmap": heatmap,
            "analysis": response.content
        }
    
    def _format_patterns(self, patterns: list) -> str:
        """Format patterns for prompt."""
        if not patterns:
            return "No patterns available"
        
        lines = []
        for i, pattern in enumerate(patterns[:5], 1):
            lines.append(f"Pattern {i}: {pattern}")
        return "\n".join(lines)
    
    def _format_heatmap(self, heatmap: list) -> str:
        """Format heatmap for prompt."""
        if not heatmap:
            return "No heatmap data available"
        
        lines = []
        for point in heatmap[:10]:
            lines.append(f"Time: {point.get('time_bucket')}, Views: {point.get('view_count')}")
        return "\n".join(lines)
    
    def get_available_functions(self) -> list:
        """
        Get available functions for this agent.
        
        Returns:
            List of function definitions
        """
        return [
            {
                "name": "get_view_patterns",
                "description": "Get view patterns for a video or time range",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "string",
                            "description": "The video ID"
                        },
                        "time_range": {
                            "type": "object",
                            "description": "Time range (start, end)",
                            "properties": {
                                "start": {"type": "string"},
                                "end": {"type": "string"}
                            }
                        }
                    }
                }
            },
            {
                "name": "get_heatmap_data",
                "description": "Get heatmap data for a video",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "string",
                            "description": "The video ID"
                        },
                        "resolution": {
                            "type": "string",
                            "enum": ["minute", "hour", "day"],
                            "description": "Time resolution"
                        }
                    },
                    "required": ["video_id"]
                }
            }
        ]
