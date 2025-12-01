"""
Tag Suggestion Agent: Proposes tags based on metadata and patterns.
"""

from typing import Any, Dict, List
from .base import AgentInterface


class TagSuggestionAgent(AgentInterface):
    """
    Agent specialized in suggesting tags based on analysis.
    """
    
    async def execute(
        self,
        input_data: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate tag suggestions.
        
        Args:
            input_data: Must contain 'metadata' and/or 'patterns'
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with suggested tags
        """
        metadata = input_data.get('metadata', {})
        patterns = input_data.get('patterns', {})
        analysis = input_data.get('analysis', '')
        
        prompt = f"""
        Based on the following information, suggest relevant tags for this video:
        
        Metadata:
        {self._format_dict(metadata)}
        
        Pattern Analysis:
        {analysis}
        
        Provide:
        1. A list of suggested tags (5-10 tags)
        2. Confidence level for each tag
        3. Reasoning for each tag
        
        Format as JSON with structure:
        {{
            "tags": [
                {{"tag": "tag_name", "confidence": 0.0-1.0, "reasoning": "..."}}
            ]
        }}
        """
        
        response = await self.model.generate(
            prompt=prompt,
            system_prompt="You are a tag suggestion expert. Suggest relevant, specific tags based on content analysis.",
            temperature=0.5
        )
        
        # Try to parse JSON from response
        tags = self._parse_tags(response.content)
        
        return {
            "success": True,
            "suggested_tags": tags,
            "raw_response": response.content
        }
    
    def _format_dict(self, data: Dict[str, Any]) -> str:
        """Format dictionary for prompt."""
        lines = []
        for key, value in data.items():
            lines.append(f"{key}: {value}")
        return "\n".join(lines)
    
    def _parse_tags(self, content: str) -> List[Dict[str, Any]]:
        """Parse tags from model response."""
        import json
        import re
        
        # Try to extract JSON
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                return parsed.get('tags', [])
            except json.JSONDecodeError:
                pass
        
        # Fallback: extract tags from text
        tags = []
        lines = content.split('\n')
        for line in lines:
            if 'tag' in line.lower() or '-' in line:
                # Simple extraction
                tag_match = re.search(r'["\']([^"\']+)["\']', line)
                if tag_match:
                    tags.append({
                        "tag": tag_match.group(1),
                        "confidence": 0.7,
                        "reasoning": "Extracted from response"
                    })
        
        return tags
    
    def get_available_functions(self) -> list:
        """
        Get available functions for this agent.
        
        Returns:
            List of function definitions
        """
        return [
            {
                "name": "suggest_tags",
                "description": "Suggest tags based on metadata and patterns",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "metadata": {
                            "type": "object",
                            "description": "Video metadata"
                        },
                        "patterns": {
                            "type": "object",
                            "description": "View patterns"
                        }
                    }
                }
            }
        ]
