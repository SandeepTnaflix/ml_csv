"""
Dataset Intelligence Agent (MVP): Main orchestrator agent.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config
from .base import AgentInterface
from .metadata_agent import MetadataAgent
from .pattern_agent import PatternAgent
from .tag_suggestion_agent import TagSuggestionAgent
from models.model_factory import create_model
from connectors.mysql_connector import MySQLConnector
from connectors.clickhouse_connector import ClickHouseConnector


class DatasetIntelligenceAgent(AgentInterface):
    """
    Main orchestrator agent that coordinates metadata, patterns, and tag suggestions.
    
    This is the MVP agent that provides comprehensive dataset intelligence.
    """
    
    def __init__(
        self,
        model=None,
        mysql_connector: Optional[MySQLConnector] = None,
        clickhouse_connector: Optional[ClickHouseConnector] = None
    ):
        """
        Initialize dataset intelligence agent.
        
        Args:
            model: Model interface (creates default if None)
            mysql_connector: MySQL connector (creates default if None)
            clickhouse_connector: ClickHouse connector (creates default if None)
        """
        if model is None:
            model = create_model()
        
        super().__init__(model)
        
        # Initialize sub-agents
        self.mysql = mysql_connector or MySQLConnector()
        self.clickhouse = clickhouse_connector or ClickHouseConnector()
        
        self.metadata_agent = MetadataAgent(model, self.mysql)
        self.pattern_agent = PatternAgent(model, self.clickhouse)
        self.tag_agent = TagSuggestionAgent(model)
        
        config = get_config()
        self.max_iterations = config.agents.get('dataset_intelligence', {}).max_iterations if hasattr(config.agents.get('dataset_intelligence', {}), 'max_iterations') else 10
    
    async def execute(
        self,
        input_data: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute comprehensive dataset intelligence analysis.
        
        Args:
            input_data: Must contain 'video_id' or 'dataset_name'
            **kwargs: Additional parameters (time_range, etc.)
            
        Returns:
            Comprehensive analysis dictionary with:
            - Summary of patterns
            - Notable correlations
            - Anomalies
            - Suggested tags
            - Explanation
            - Next steps for analysts
        """
        video_id = input_data.get('video_id')
        dataset_name = input_data.get('dataset_name')
        
        if not video_id and not dataset_name:
            raise ValueError("Either video_id or dataset_name is required")
        
        results = {
            "video_id": video_id,
            "dataset_name": dataset_name,
            "components": {}
        }
        
        # Step 1: Get metadata (if video_id provided)
        if video_id:
            try:
                metadata_result = await self.metadata_agent.execute(
                    {"video_id": video_id}
                )
                results["components"]["metadata"] = metadata_result
            except Exception as e:
                results["components"]["metadata"] = {
                    "success": False,
                    "error": str(e)
                }
        
        # Step 2: Get patterns
        try:
            pattern_result = await self.pattern_agent.execute(
                {"video_id": video_id, "dataset_name": dataset_name},
                **kwargs
            )
            results["components"]["patterns"] = pattern_result
        except Exception as e:
            results["components"]["patterns"] = {
                "success": False,
                "error": str(e)
            }
        
        # Step 3: Generate tag suggestions
        try:
            tag_input = {
                "metadata": results["components"].get("metadata", {}).get("metadata", {}),
                "patterns": results["components"].get("patterns", {}),
                "analysis": results["components"].get("patterns", {}).get("analysis", "")
            }
            tag_result = await self.tag_agent.execute(tag_input)
            results["components"]["tags"] = tag_result
        except Exception as e:
            results["components"]["tags"] = {
                "success": False,
                "error": str(e)
            }
        
        # Step 4: Generate comprehensive summary using function calling
        summary = await self._generate_comprehensive_summary(results)
        results["summary"] = summary
        
        return results
    
    async def _generate_comprehensive_summary(
        self,
        results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate comprehensive summary using the model with function calling.
        
        Args:
            results: Results from all sub-agents
            
        Returns:
            Comprehensive summary dictionary
        """
        # Prepare context
        context_parts = []
        
        if "metadata" in results["components"]:
            meta = results["components"]["metadata"]
            if meta.get("success"):
                context_parts.append(f"Metadata: {meta.get('analysis', 'N/A')}")
        
        if "patterns" in results["components"]:
            patterns = results["components"]["patterns"]
            if patterns.get("success"):
                context_parts.append(f"Patterns: {patterns.get('analysis', 'N/A')}")
        
        if "tags" in results["components"]:
            tags = results["components"]["tags"]
            if tags.get("success"):
                context_parts.append(f"Suggested Tags: {tags.get('suggested_tags', [])}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""
        Based on the following analysis components, provide a comprehensive summary:
        
        {context}
        
        Provide:
        1. Executive summary of patterns
        2. Notable correlations between metadata and view patterns
        3. Anomalies or outliers detected
        4. Recommended tags with justification
        5. Clear explanation of findings
        6. Next steps for data analysts
        
        Format your response as structured analysis.
        """
        
        # Use function calling to structure the response
        functions = self.get_available_functions()
        
        response = await self.model.function_call(
            prompt=prompt,
            functions=functions,
            system_prompt="""You are a senior data intelligence analyst. 
            Provide clear, actionable insights based on video metadata and view patterns.
            Structure your analysis professionally.""",
            temperature=0.3
        )
        
        # If function calls were made, execute them (for future extensibility)
        if response.function_calls:
            # Process function calls if needed
            pass
        
        return {
            "analysis": response.content,
            "function_calls": [
                fc.dict() for fc in (response.function_calls or [])
            ]
        }
    
    def get_available_functions(self) -> list:
        """
        Get all available functions from sub-agents.
        
        Returns:
            Combined list of function definitions
        """
        functions = []
        
        # Add functions from sub-agents
        functions.extend(self.metadata_agent.get_available_functions())
        functions.extend(self.pattern_agent.get_available_functions())
        functions.extend(self.tag_agent.get_available_functions())
        
        # Add orchestrator-level functions
        functions.extend([
            {
                "name": "generate_summary",
                "description": "Generate comprehensive summary of all analysis components",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "components": {
                            "type": "object",
                            "description": "Analysis components from sub-agents"
                        }
                    }
                }
            }
        ])
        
        return functions
