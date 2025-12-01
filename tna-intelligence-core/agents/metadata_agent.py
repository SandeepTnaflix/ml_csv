"""
Metadata Agent: Extracts and summarizes video metadata from MySQL.
"""

from typing import Any, Dict
from .base import AgentInterface
from connectors.mysql_connector import MySQLConnector


class MetadataAgent(AgentInterface):
    """
    Agent specialized in retrieving and analyzing video metadata.
    """
    
    def __init__(self, model, mysql_connector: MySQLConnector = None):
        """
        Initialize metadata agent.
        
        Args:
            model: Model interface
            mysql_connector: MySQL connector instance
        """
        super().__init__(model)
        self.mysql = mysql_connector or MySQLConnector()
        self._connected = False
    
    async def _ensure_connected(self):
        """Ensure MySQL connection is established."""
        if not self._connected:
            await self.mysql.connect()
            self._connected = True
    
    async def execute(
        self,
        input_data: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute metadata retrieval and analysis.
        
        Args:
            input_data: Must contain 'video_id' key
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with metadata and analysis
        """
        await self._ensure_connected()
        
        video_id = input_data.get('video_id')
        if not video_id:
            raise ValueError("video_id is required")
        
        # Get metadata
        metadata = await self.mysql.get_video_metadata(video_id)
        
        if not metadata:
            return {
                "success": False,
                "error": f"Video {video_id} not found"
            }
        
        # Generate summary using model
        prompt = f"""
        Analyze the following video metadata and provide:
        1. A concise summary
        2. Key characteristics
        3. Notable features
        
        Metadata:
        {self._format_metadata(metadata)}
        """
        
        response = await self.model.generate(
            prompt=prompt,
            system_prompt="You are a video metadata analyst. Provide clear, structured analysis.",
            temperature=0.3
        )
        
        return {
            "success": True,
            "video_id": video_id,
            "metadata": metadata,
            "analysis": response.content
        }
    
    def _format_metadata(self, metadata: Dict[str, Any]) -> str:
        """Format metadata for prompt."""
        lines = []
        for key, value in metadata.items():
            lines.append(f"{key}: {value}")
        return "\n".join(lines)
    
    def get_available_functions(self) -> list:
        """
        Get available functions for this agent.
        
        Returns:
            List of function definitions
        """
        return [
            {
                "name": "get_video_metadata",
                "description": "Get metadata for a specific video",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "string",
                            "description": "The video ID"
                        }
                    },
                    "required": ["video_id"]
                }
            }
        ]
