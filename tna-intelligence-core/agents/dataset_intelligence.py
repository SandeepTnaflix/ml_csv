"""
Dataset Intelligence Agent (MVP).
Analyzes datasets, patterns, correlations, and suggests tags.
"""

import json
from typing import Any, Dict, List, Optional
from datetime import datetime

from .base import BaseAgent, AgentResponse, AgentError
from ..models import Message, MessageRole, FunctionDefinition
from ..connectors import ClickHouseConnector, MySQLConnector


class DatasetIntelligenceAgent(BaseAgent):
    """
    Dataset Intelligence Agent - MVP implementation.
    
    Capabilities:
    - Query video metadata from MySQL
    - Query view patterns/heatmaps from ClickHouse
    - Generate summaries and insights
    - Identify correlations and anomalies
    - Suggest tags
    - Provide next steps for analysts
    """
    
    def __init__(
        self,
        model,
        connectors: Dict[str, Any],
        config: Dict[str, Any]
    ):
        """Initialize Dataset Intelligence Agent."""
        super().__init__(model, connectors, config)
        self.max_iterations = config.get("max_iterations", 10)
        self.enable_function_calling = config.get("enable_function_calling", True)
        self.enable_rag = config.get("enable_rag", True)
        
        # Get connectors
        self.mysql: Optional[MySQLConnector] = connectors.get("mysql")
        self.clickhouse: Optional[ClickHouseConnector] = connectors.get("clickhouse")
        
        # Define available functions
        self.functions = self._define_functions()
    
    def _define_functions(self) -> List[FunctionDefinition]:
        """Define available functions for function calling."""
        return [
            FunctionDefinition(
                name="get_video_metadata",
                description="Get video metadata from MySQL database. Use this to retrieve video information like title, description, tags, view counts, etc.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "integer",
                            "description": "Video ID to retrieve metadata for"
                        }
                    },
                    "required": ["video_id"]
                }
            ),
            FunctionDefinition(
                name="get_view_patterns",
                description="Get view patterns and heatmap data from ClickHouse. Use this to analyze viewing trends, peak hours, completion rates, etc.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "integer",
                            "description": "Video ID to get patterns for"
                        },
                        "date_from": {
                            "type": "string",
                            "description": "Start date in YYYY-MM-DD format"
                        },
                        "date_to": {
                            "type": "string",
                            "description": "End date in YYYY-MM-DD format"
                        }
                    },
                    "required": []
                }
            ),
            FunctionDefinition(
                name="get_heatmap_data",
                description="Get detailed heatmap data for a video showing viewing patterns over time.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "integer",
                            "description": "Video ID"
                        },
                        "aggregation": {
                            "type": "string",
                            "enum": ["hourly", "daily", "weekly"],
                            "description": "Aggregation level for heatmap data"
                        }
                    },
                    "required": ["video_id"]
                }
            ),
            FunctionDefinition(
                name="get_video_tags",
                description="Get existing tags for a video from MySQL.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "integer",
                            "description": "Video ID"
                        }
                    },
                    "required": ["video_id"]
                }
            )
        ]
    
    async def _execute_function(
        self,
        function_name: str,
        arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute a function call.
        
        Args:
            function_name: Name of function to execute
            arguments: Function arguments
            
        Returns:
            Function result as dictionary
        """
        try:
            if function_name == "get_video_metadata":
                if not self.mysql:
                    return {"error": "MySQL connector not available"}
                result = await self.mysql.get_video_metadata(
                    video_id=arguments.get("video_id")
                )
                return {
                    "success": True,
                    "data": result.data,
                    "row_count": result.row_count
                }
            
            elif function_name == "get_view_patterns":
                if not self.clickhouse:
                    return {"error": "ClickHouse connector not available"}
                result = await self.clickhouse.get_view_patterns(
                    video_id=arguments.get("video_id"),
                    date_from=arguments.get("date_from"),
                    date_to=arguments.get("date_to")
                )
                return {
                    "success": True,
                    "data": result.data,
                    "row_count": result.row_count
                }
            
            elif function_name == "get_heatmap_data":
                if not self.clickhouse:
                    return {"error": "ClickHouse connector not available"}
                result = await self.clickhouse.get_heatmap_data(
                    video_id=arguments.get("video_id"),
                    aggregation=arguments.get("aggregation", "daily")
                )
                return {
                    "success": True,
                    "data": result.data,
                    "row_count": result.row_count
                }
            
            elif function_name == "get_video_tags":
                if not self.mysql:
                    return {"error": "MySQL connector not available"}
                result = await self.mysql.get_video_tags(
                    video_id=arguments.get("video_id")
                )
                return {
                    "success": True,
                    "data": result.data,
                    "row_count": result.row_count
                }
            
            else:
                return {"error": f"Unknown function: {function_name}"}
        
        except Exception as e:
            return {"error": str(e)}
    
    def _extract_video_id(self, query: str) -> Optional[int]:
        """
        Try to extract video_id from query.
        
        Args:
            query: User query
            
        Returns:
            Video ID if found, None otherwise
        """
        import re
        # Look for patterns like "video 123", "video_id: 123", "id: 123", etc.
        patterns = [
            r'video[_\s]*id[:\s]*(\d+)',
            r'video\s+(\d+)',
            r'id[:\s]*(\d+)',
            r'#(\d+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    continue
        
        return None
    
    async def process(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """
        Process a dataset intelligence query.
        
        Args:
            query: User query (can include video_id or dataset name)
            context: Optional context dictionary
            
        Returns:
            AgentResponse with analysis results
        """
        reasoning_steps = []
        
        # Build system prompt
        system_prompt = """You are a Dataset Intelligence Agent for TNAflix. Your job is to:
1. Analyze video metadata and view patterns
2. Identify correlations and anomalies
3. Generate insights and summaries
4. Suggest relevant tags
5. Provide actionable next steps for analysts

You have access to functions that can query MySQL (metadata) and ClickHouse (view patterns).
Use these functions to gather data before providing your analysis.

When analyzing data:
- Look for patterns in viewing behavior
- Identify correlations between metadata and view patterns
- Detect anomalies (unusual spikes, drops, etc.)
- Suggest tags based on content and patterns
- Provide clear, actionable insights"""
        
        messages = [
            Message(role=MessageRole.SYSTEM, content=system_prompt),
            Message(role=MessageRole.USER, content=query)
        ]
        
        # Try to extract video_id from query
        video_id = self._extract_video_id(query)
        if video_id:
            reasoning_steps.append(f"Detected video_id: {video_id}")
            # Automatically fetch metadata
            if self.mysql:
                try:
                    metadata_result = await self.mysql.get_video_metadata(video_id=video_id)
                    if metadata_result.data:
                        metadata_str = json.dumps(metadata_result.data[0], indent=2)
                        messages.append(Message(
                            role=MessageRole.ASSISTANT,
                            content=f"I found video metadata:\n{metadata_str}"
                        ))
                        reasoning_steps.append("Fetched video metadata")
                except Exception as e:
                    reasoning_steps.append(f"Error fetching metadata: {str(e)}")
        
        # Generate response with function calling
        try:
            if self.enable_function_calling and self.functions:
                response = await self.model.generate(
                    messages=messages,
                    functions=self.functions
                )
            else:
                response = await self.model.generate(messages=messages)
            
            # Check for function calls in response
            function_calls = []
            if response.function_calls:
                reasoning_steps.append(f"Executing {len(response.function_calls)} function calls")
                for func_call in response.function_calls:
                    func_name = func_call.get("name")
                    func_args = func_call.get("arguments", {})
                    
                    if isinstance(func_args, str):
                        func_args = json.loads(func_args)
                    
                    func_result = await self._execute_function(func_name, func_args)
                    function_calls.append({
                        "function": func_name,
                        "arguments": func_args,
                        "result": func_result
                    })
                    
                    # Add function result to conversation
                    messages.append(Message(
                        role=MessageRole.FUNCTION,
                        name=func_name,
                        content=json.dumps(func_result)
                    ))
                
                # Generate final response with function results
                messages.append(Message(
                    role=MessageRole.USER,
                    content="Based on the data retrieved, provide a comprehensive analysis including: summary, patterns, correlations, anomalies, suggested tags, and next steps for analysts."
                ))
                
                final_response = await self.model.generate(messages=messages)
                content = final_response.content
            else:
                content = response.content
            
            # Build metadata
            metadata = {
                "model": self.model.model_name,
                "timestamp": datetime.now().isoformat(),
                "reasoning_steps": reasoning_steps,
                "function_calls_count": len(function_calls) if function_calls else 0,
                "video_id": video_id
            }
            
            return AgentResponse(
                content=content,
                metadata=metadata,
                function_calls=function_calls if function_calls else None,
                reasoning_steps=reasoning_steps
            )
        
        except Exception as e:
            raise AgentError(f"Failed to process query: {str(e)}") from e
