"""
Phi-3 model implementation stub.
Similar structure to Mistral, can be implemented later.
"""

from typing import Any, Dict, List, Optional
from .base import (
    BaseModel,
    Message,
    FunctionDefinition,
    ModelResponse,
    ModelLoadError
)


class Phi3Model(BaseModel):
    """
    Phi-3 model implementation (stub).
    
    TODO: Implement Phi-3 specific loading and generation logic.
    """
    
    async def load(self) -> None:
        """Load Phi-3 model."""
        raise NotImplementedError("Phi-3 model not yet implemented")
    
    async def unload(self) -> None:
        """Unload Phi-3 model."""
        pass
    
    async def generate(
        self,
        messages: List[Message],
        functions: Optional[List[FunctionDefinition]] = None,
        **kwargs
    ) -> ModelResponse:
        """Generate response (stub)."""
        raise NotImplementedError("Phi-3 model not yet implemented")
    
    async def generate_stream(
        self,
        messages: List[Message],
        functions: Optional[List[FunctionDefinition]] = None,
        **kwargs
    ) -> Any:
        """Generate streaming response (stub)."""
        raise NotImplementedError("Phi-3 model not yet implemented")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens (stub)."""
        return len(text) // 4
