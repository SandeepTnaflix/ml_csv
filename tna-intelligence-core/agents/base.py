"""
Base Agent Interface
====================

Abstract base class for all domain-specialized agents.

Agents are autonomous entities that can:
- Use tools to gather information
- Reason about data
- Generate insights
- Make recommendations

Usage:
    class MyAgent(BaseAgent):
        async def run(self, query, context):
            # Agent logic here
            pass
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
import json

from core.config import Config
from models.base import BaseLLM, Message, ToolDefinition

logger = logging.getLogger(__name__)


class AgentStatus(Enum):
    """Agent execution status."""
    IDLE = "idle"
    THINKING = "thinking"
    EXECUTING_TOOL = "executing_tool"
    GENERATING = "generating"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class Tool:
    """
    Tool definition for agent use.
    
    A tool is a function that the agent can call to gather information
    or perform actions.
    """
    name: str
    description: str
    parameters: Dict[str, Any]
    required: List[str] = field(default_factory=list)
    func: Optional[Callable] = None
    
    def to_definition(self) -> ToolDefinition:
        """Convert to ToolDefinition for LLM."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            required=self.required
        )
    
    async def execute(self, **kwargs) -> Any:
        """
        Execute the tool function.
        
        Args:
            **kwargs: Tool arguments
            
        Returns:
            Tool execution result
        """
        if self.func is None:
            raise NotImplementedError(f"Tool {self.name} has no implementation")
        
        # Check if function is async
        import asyncio
        if asyncio.iscoroutinefunction(self.func):
            return await self.func(**kwargs)
        else:
            return self.func(**kwargs)


@dataclass
class AgentStep:
    """A single step in agent execution."""
    step_number: int
    action: str  # "think", "tool_call", "respond"
    content: str
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    tool_result: Optional[Any] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AgentResult:
    """
    Result from agent execution.
    
    Contains the final response and execution trace.
    """
    query: str
    response: str
    steps: List[AgentStep] = field(default_factory=list)
    status: AgentStatus = AgentStatus.COMPLETED
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def success(self) -> bool:
        """Check if execution was successful."""
        return self.status == AgentStatus.COMPLETED and self.error is None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "response": self.response,
            "status": self.status.value,
            "error": self.error,
            "steps": [
                {
                    "step": s.step_number,
                    "action": s.action,
                    "tool": s.tool_name,
                    "content": s.content[:200] if s.content else None
                }
                for s in self.steps
            ],
            "metadata": self.metadata
        }


class BaseAgent(ABC):
    """
    Abstract base class for agents.
    
    Provides:
    - Tool management
    - LLM interaction
    - Execution tracing
    - Error handling
    """
    
    def __init__(
        self,
        config: Config,
        llm: Optional[BaseLLM] = None,
        name: str = "Agent",
        description: str = ""
    ):
        """
        Initialize the agent.
        
        Args:
            config: Global configuration
            llm: LLM instance (created from config if not provided)
            name: Agent name
            description: Agent description
        """
        self.config = config
        self._llm = llm
        self.name = name
        self.description = description
        self._tools: Dict[str, Tool] = {}
        self._status = AgentStatus.IDLE
        self._initialized = False
    
    @property
    def status(self) -> AgentStatus:
        """Get current agent status."""
        return self._status
    
    async def initialize(self) -> None:
        """Initialize the agent."""
        if self._initialized:
            return
        
        # Initialize LLM if needed
        if self._llm is None:
            from core.registry import get_registry
            registry = get_registry()
            llm_config = self.config.model.llm
            self._llm = registry.create_llm(llm_config.provider, llm_config)
        
        if not self._llm.is_loaded:
            await self._llm.load()
        
        # Register tools
        self._register_tools()
        
        self._initialized = True
        logger.info(f"{self.name} initialized with {len(self._tools)} tools")
    
    def _register_tools(self) -> None:
        """
        Register agent tools.
        
        Override in subclass to register domain-specific tools.
        """
        pass
    
    def register_tool(self, tool: Tool) -> None:
        """
        Register a tool for agent use.
        
        Args:
            tool: Tool to register
        """
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")
    
    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List available tool names."""
        return list(self._tools.keys())
    
    @abstractmethod
    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """
        Execute the agent on a query.
        
        Args:
            query: User query or task description
            context: Optional context dictionary
            
        Returns:
            AgentResult with response and execution trace
        """
        pass
    
    async def _think(
        self,
        messages: List[Message],
        available_tools: Optional[List[Tool]] = None
    ) -> Dict[str, Any]:
        """
        Have the LLM think and potentially decide on tool use.
        
        Args:
            messages: Conversation messages
            available_tools: Tools available for this step
            
        Returns:
            Dict with 'response', 'tool_calls', or both
        """
        self._status = AgentStatus.THINKING
        
        if available_tools:
            tool_defs = [t.to_definition() for t in available_tools]
            response = await self._llm.chat(messages, tools=tool_defs)
        else:
            response = await self._llm.chat(messages)
        
        result = {"response": response.text}
        
        # Check for tool calls in metadata
        if "tool_calls" in response.metadata:
            result["tool_calls"] = response.metadata["tool_calls"]
        
        return result
    
    async def _execute_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any]
    ) -> Any:
        """
        Execute a tool by name.
        
        Args:
            tool_name: Name of the tool
            tool_args: Tool arguments
            
        Returns:
            Tool execution result
        """
        self._status = AgentStatus.EXECUTING_TOOL
        
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        logger.debug(f"Executing tool: {tool_name} with {tool_args}")
        
        try:
            result = await tool.execute(**tool_args)
            return result
        except Exception as e:
            logger.error(f"Tool {tool_name} failed: {e}")
            return {"error": str(e)}
    
    def _format_tool_result(self, result: Any) -> str:
        """Format tool result for LLM consumption."""
        if isinstance(result, dict):
            return json.dumps(result, indent=2, default=str)
        elif isinstance(result, list):
            return json.dumps(result, indent=2, default=str)
        else:
            return str(result)
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        pass


class ReActAgent(BaseAgent):
    """
    ReAct (Reason + Act) agent implementation.
    
    Uses the ReAct pattern:
    1. Thought: Reason about what to do
    2. Action: Call a tool
    3. Observation: Get tool result
    4. Repeat until done
    """
    
    SYSTEM_PROMPT = """You are a data analysis agent for TNA Intelligence.
You have access to tools to query databases and analyze data.
Use the following format:

Thought: Think about what you need to do
Action: Choose a tool and provide arguments as JSON
Observation: You will see the tool result here
... (repeat Thought/Action/Observation as needed)
Final Answer: Provide your final response

Available tools:
{tools}

Begin!"""

    def __init__(
        self,
        config: Config,
        llm: Optional[BaseLLM] = None,
        max_iterations: int = 5,
        **kwargs
    ):
        """
        Initialize the ReAct agent.
        
        Args:
            config: Configuration
            llm: LLM instance
            max_iterations: Maximum reasoning iterations
            **kwargs: Additional BaseAgent args
        """
        super().__init__(config, llm, **kwargs)
        self.max_iterations = max_iterations
    
    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """
        Execute the agent using ReAct pattern.
        
        Args:
            query: User query
            context: Optional context
            
        Returns:
            AgentResult with response
        """
        await self.initialize()
        
        steps = []
        step_number = 0
        
        # Build tool descriptions
        tool_desc = "\n".join([
            f"- {t.name}: {t.description}"
            for t in self._tools.values()
        ])
        
        system_prompt = self.SYSTEM_PROMPT.format(tools=tool_desc)
        
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=f"Query: {query}")
        ]
        
        if context:
            messages.append(Message(
                role="user",
                content=f"Context: {json.dumps(context, default=str)}"
            ))
        
        try:
            for iteration in range(self.max_iterations):
                step_number += 1
                
                # Get LLM response
                result = await self._think(messages, list(self._tools.values()))
                response_text = result["response"]
                
                # Check for tool calls
                if "tool_calls" in result and result["tool_calls"]:
                    for tool_call in result["tool_calls"]:
                        tool_name = tool_call.name
                        tool_args = tool_call.arguments
                        
                        # Record step
                        steps.append(AgentStep(
                            step_number=step_number,
                            action="tool_call",
                            content=f"Calling {tool_name}",
                            tool_name=tool_name,
                            tool_args=tool_args
                        ))
                        
                        # Execute tool
                        tool_result = await self._execute_tool(tool_name, tool_args)
                        
                        steps[-1].tool_result = tool_result
                        
                        # Add to conversation
                        messages.append(Message(
                            role="assistant",
                            content=f"Action: {tool_name}\nArguments: {json.dumps(tool_args)}"
                        ))
                        messages.append(Message(
                            role="user",
                            content=f"Observation: {self._format_tool_result(tool_result)}"
                        ))
                
                # Check for final answer
                elif "Final Answer:" in response_text or iteration == self.max_iterations - 1:
                    # Extract final answer
                    if "Final Answer:" in response_text:
                        final_answer = response_text.split("Final Answer:")[-1].strip()
                    else:
                        final_answer = response_text
                    
                    steps.append(AgentStep(
                        step_number=step_number,
                        action="respond",
                        content=final_answer
                    ))
                    
                    self._status = AgentStatus.COMPLETED
                    
                    return AgentResult(
                        query=query,
                        response=final_answer,
                        steps=steps,
                        status=AgentStatus.COMPLETED,
                        metadata={
                            "iterations": iteration + 1,
                            "tools_used": [s.tool_name for s in steps if s.tool_name]
                        }
                    )
                
                else:
                    # Add thought to conversation
                    steps.append(AgentStep(
                        step_number=step_number,
                        action="think",
                        content=response_text
                    ))
                    
                    messages.append(Message(role="assistant", content=response_text))
            
            # Max iterations reached
            return AgentResult(
                query=query,
                response="Maximum iterations reached without final answer.",
                steps=steps,
                status=AgentStatus.COMPLETED,
                metadata={"max_iterations_reached": True}
            )
            
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            self._status = AgentStatus.ERROR
            
            return AgentResult(
                query=query,
                response="",
                steps=steps,
                status=AgentStatus.ERROR,
                error=str(e)
            )
