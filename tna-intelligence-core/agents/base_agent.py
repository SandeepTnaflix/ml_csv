"""
Base agent framework for TNA Intelligence Core.

Provides abstract interface and utilities for building specialized agents.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
import json

from models import BaseModel, Message, ModelResponse, ToolDefinition


class AgentStatus(Enum):
    """Agent execution status."""
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class AgentMessage:
    """Message in agent conversation."""
    role: str  # system, user, assistant, tool
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """Tool/function call request."""
    name: str
    arguments: Dict[str, Any]
    call_id: Optional[str] = None


@dataclass
class ToolResult:
    """Tool execution result."""
    call_id: str
    name: str
    result: Any
    error: Optional[str] = None


@dataclass
class AgentResponse:
    """Agent execution response."""
    content: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    status: AgentStatus = AgentStatus.COMPLETED
    metadata: Dict[str, Any] = field(default_factory=dict)
    conversation_history: List[AgentMessage] = field(default_factory=list)


class Tool:
    """
    Tool/function that agents can call.
    
    Wraps a function with metadata for the model.
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable[..., Awaitable[Any]]
    ):
        """
        Initialize tool.
        
        Args:
            name: Tool name
            description: Tool description for model
            parameters: JSON schema for parameters
            function: Async function to execute
        """
        self.name = name
        self.description = description
        self.parameters = parameters
        self.function = function
    
    def to_definition(self) -> ToolDefinition:
        """Convert to ToolDefinition for model."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters
        )
    
    async def execute(self, **kwargs) -> Any:
        """Execute tool function."""
        return await self.function(**kwargs)


class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    
    Provides:
    - Tool calling framework
    - Conversation management
    - Model interaction
    - Error handling
    """
    
    def __init__(
        self,
        name: str,
        model: BaseModel,
        config: Dict[str, Any],
        system_prompt: Optional[str] = None
    ):
        """
        Initialize agent.
        
        Args:
            name: Agent name
            model: Language model
            config: Agent configuration
            system_prompt: Optional system prompt
        """
        self.name = name
        self.model = model
        self.config = config
        self.system_prompt = system_prompt or self._default_system_prompt()
        
        self.max_iterations = config.get('max_iterations', 10)
        self.temperature = config.get('temperature', 0.3)
        self.max_tokens = config.get('max_tokens', 2048)
        
        self.tools: Dict[str, Tool] = {}
        self.conversation: List[AgentMessage] = []
        self.status = AgentStatus.IDLE
        
        self._register_tools()
    
    @abstractmethod
    def _default_system_prompt(self) -> str:
        """
        Get default system prompt for this agent.
        
        Returns:
            System prompt string
        """
        pass
    
    @abstractmethod
    def _register_tools(self) -> None:
        """
        Register tools that this agent can use.
        
        Call self.register_tool() for each tool.
        """
        pass
    
    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable[..., Awaitable[Any]]
    ) -> None:
        """
        Register a tool for the agent.
        
        Args:
            name: Tool name
            description: Tool description
            parameters: JSON schema for parameters
            function: Async function to execute
        """
        tool = Tool(name, description, parameters, function)
        self.tools[name] = tool
    
    async def run(
        self,
        user_message: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """
        Run agent with user message.
        
        Args:
            user_message: User's input message
            context: Optional context dictionary
            
        Returns:
            AgentResponse with results
        """
        self.status = AgentStatus.THINKING
        
        # Initialize conversation
        if not self.conversation or self.conversation[0].role != "system":
            self.conversation.insert(0, AgentMessage(
                role="system",
                content=self.system_prompt
            ))
        
        # Add user message
        self.conversation.append(AgentMessage(
            role="user",
            content=user_message,
            metadata=context or {}
        ))
        
        # Run agent loop with tool calling
        iterations = 0
        while iterations < self.max_iterations:
            iterations += 1
            
            # Get model response
            response = await self._get_model_response()
            
            # Check for tool calls
            if response.tool_calls:
                # Execute tools
                tool_results = await self._execute_tools(response.tool_calls)
                
                # Add tool results to conversation
                for result in tool_results:
                    self.conversation.append(AgentMessage(
                        role="tool",
                        content=json.dumps(result.result) if not result.error else f"Error: {result.error}",
                        metadata={'tool_name': result.name, 'call_id': result.call_id}
                    ))
                
                # Continue loop to get final answer
                continue
            else:
                # No tool calls, we have final answer
                self.status = AgentStatus.COMPLETED
                
                return AgentResponse(
                    content=response.content,
                    status=AgentStatus.COMPLETED,
                    conversation_history=self.conversation.copy()
                )
        
        # Max iterations reached
        self.status = AgentStatus.ERROR
        return AgentResponse(
            content="Maximum iterations reached without completion",
            status=AgentStatus.ERROR,
            conversation_history=self.conversation.copy()
        )
    
    async def _get_model_response(self) -> ModelResponse:
        """
        Get response from model.
        
        Returns:
            ModelResponse
        """
        # Convert conversation to model messages
        messages = [
            Message(role=msg.role, content=msg.content)
            for msg in self.conversation
        ]
        
        # Get tool definitions if available
        tools = [tool.to_definition() for tool in self.tools.values()] if self.tools else None
        
        # Call model
        response = await self.model.chat(
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            tools=tools
        )
        
        # Add to conversation
        self.conversation.append(AgentMessage(
            role="assistant",
            content=response.content or "",
            metadata={'tool_calls': response.tool_calls}
        ))
        
        return response
    
    async def _execute_tools(
        self,
        tool_calls: List[Dict[str, Any]]
    ) -> List[ToolResult]:
        """
        Execute tool calls.
        
        Args:
            tool_calls: List of tool call specifications
            
        Returns:
            List of tool results
        """
        self.status = AgentStatus.ACTING
        results = []
        
        for call in tool_calls:
            call_id = call.get('id', '')
            function_data = call.get('function', {})
            function_name = function_data.get('name', '')
            arguments = function_data.get('arguments', {})
            
            # Parse arguments if string
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    results.append(ToolResult(
                        call_id=call_id,
                        name=function_name,
                        result=None,
                        error="Invalid JSON arguments"
                    ))
                    continue
            
            # Get tool
            tool = self.tools.get(function_name)
            if not tool:
                results.append(ToolResult(
                    call_id=call_id,
                    name=function_name,
                    result=None,
                    error=f"Tool '{function_name}' not found"
                ))
                continue
            
            # Execute tool
            try:
                result = await tool.execute(**arguments)
                results.append(ToolResult(
                    call_id=call_id,
                    name=function_name,
                    result=result,
                    error=None
                ))
            except Exception as e:
                results.append(ToolResult(
                    call_id=call_id,
                    name=function_name,
                    result=None,
                    error=str(e)
                ))
        
        self.status = AgentStatus.THINKING
        return results
    
    def reset(self) -> None:
        """Reset agent conversation and state."""
        self.conversation.clear()
        self.status = AgentStatus.IDLE
    
    def get_conversation(self) -> List[AgentMessage]:
        """Get conversation history."""
        return self.conversation.copy()


def create_tool_schema(
    name: str,
    description: str,
    properties: Dict[str, Dict[str, Any]],
    required: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Helper function to create tool parameter schema.
    
    Args:
        name: Parameter name
        description: Parameter description
        properties: Property definitions (name -> {type, description, ...})
        required: List of required property names
        
    Returns:
        JSON schema dictionary
    """
    return {
        "type": "object",
        "properties": properties,
        "required": required or []
    }
