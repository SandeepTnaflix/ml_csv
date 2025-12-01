"""
Agent Orchestrator
==================

Coordinates multiple agents to solve complex tasks.

Features:
- Multi-agent coordination
- Task routing
- Result aggregation
- Error handling and retry logic
- Async execution

Usage:
    from core.orchestrator import AgentOrchestrator
    
    orchestrator = AgentOrchestrator(config)
    result = await orchestrator.run("Analyze video patterns for video_id=12345")
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from core.config import Config, get_config
from core.registry import get_registry

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskResult:
    """Result of a task execution."""
    task_id: str
    status: TaskStatus
    agent_name: str
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def success(self) -> bool:
        """Check if the task completed successfully."""
        return self.status == TaskStatus.COMPLETED


@dataclass
class OrchestratorResult:
    """Result of orchestrator execution."""
    query: str
    tasks: List[TaskResult]
    final_response: Optional[str] = None
    total_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def success(self) -> bool:
        """Check if all tasks completed successfully."""
        return all(t.success for t in self.tasks)


class AgentOrchestrator:
    """
    Orchestrates multiple agents to solve complex tasks.
    
    The orchestrator:
    1. Analyzes the incoming query
    2. Routes to appropriate agents
    3. Coordinates execution (parallel or sequential)
    4. Aggregates results
    5. Generates final response
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the orchestrator.
        
        Args:
            config: Configuration instance (uses global if not provided)
        """
        self.config = config or get_config()
        self.registry = get_registry()
        self._agents: Dict[str, Any] = {}
        self._initialized = False
        
    async def initialize(self) -> None:
        """
        Initialize all enabled agents.
        
        Loads and initializes agents based on configuration.
        """
        if self._initialized:
            return
            
        agents_config = self.config.agents
        
        # Load dataset intelligence agent
        if agents_config.dataset_intelligence.enabled:
            try:
                agent = self.registry.create_agent(
                    "dataset_intelligence",
                    config=self.config
                )
                self._agents["dataset_intelligence"] = agent
                logger.info("Loaded dataset_intelligence agent")
            except KeyError:
                logger.warning("dataset_intelligence agent not registered")
        
        # Load metadata agent
        if agents_config.metadata.enabled:
            try:
                agent = self.registry.create_agent("metadata", config=self.config)
                self._agents["metadata"] = agent
                logger.info("Loaded metadata agent")
            except KeyError:
                logger.debug("metadata agent not registered")
        
        # Load pattern agent
        if agents_config.pattern.enabled:
            try:
                agent = self.registry.create_agent("pattern", config=self.config)
                self._agents["pattern"] = agent
                logger.info("Loaded pattern agent")
            except KeyError:
                logger.debug("pattern agent not registered")
        
        # Load tag suggestion agent
        if agents_config.tag_suggestion.enabled:
            try:
                agent = self.registry.create_agent("tag_suggestion", config=self.config)
                self._agents["tag_suggestion"] = agent
                logger.info("Loaded tag_suggestion agent")
            except KeyError:
                logger.debug("tag_suggestion agent not registered")
        
        self._initialized = True
        logger.info(f"Orchestrator initialized with {len(self._agents)} agents")
    
    async def run(
        self, 
        query: str,
        context: Optional[Dict[str, Any]] = None,
        agents: Optional[List[str]] = None
    ) -> OrchestratorResult:
        """
        Execute a query using the appropriate agents.
        
        Args:
            query: The user's query or task description
            context: Optional context dictionary
            agents: Optional list of specific agents to use
            
        Returns:
            OrchestratorResult with all task results
        """
        start_time = datetime.now()
        
        # Ensure initialization
        await self.initialize()
        
        # Determine which agents to use
        target_agents = self._route_query(query, agents)
        
        if not target_agents:
            return OrchestratorResult(
                query=query,
                tasks=[],
                final_response="No suitable agents found for this query.",
                total_time_ms=0.0
            )
        
        # Execute tasks
        tasks = []
        for agent_name in target_agents:
            task = self._execute_agent(agent_name, query, context or {})
            tasks.append(task)
        
        # Run all tasks (could be parallel or sequential based on dependencies)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        task_results = []
        for i, result in enumerate(results):
            agent_name = target_agents[i]
            
            if isinstance(result, Exception):
                task_results.append(TaskResult(
                    task_id=f"{agent_name}_{i}",
                    status=TaskStatus.FAILED,
                    agent_name=agent_name,
                    error=str(result)
                ))
            else:
                task_results.append(result)
        
        # Generate final response
        final_response = self._aggregate_results(query, task_results)
        
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds() * 1000
        
        return OrchestratorResult(
            query=query,
            tasks=task_results,
            final_response=final_response,
            total_time_ms=total_time,
            metadata={
                "agents_used": target_agents,
                "timestamp": start_time.isoformat()
            }
        )
    
    def _route_query(
        self, 
        query: str, 
        requested_agents: Optional[List[str]] = None
    ) -> List[str]:
        """
        Route the query to appropriate agents.
        
        Args:
            query: The user's query
            requested_agents: Explicitly requested agents
            
        Returns:
            List of agent names to execute
        """
        if requested_agents:
            # Filter to only registered agents
            return [a for a in requested_agents if a in self._agents]
        
        # Simple keyword-based routing (can be enhanced with LLM-based routing)
        agents = []
        query_lower = query.lower()
        
        # Always include dataset intelligence for data queries
        if "dataset_intelligence" in self._agents:
            if any(kw in query_lower for kw in [
                "analyze", "pattern", "insight", "summary", "dataset",
                "video", "view", "heatmap", "correlation", "anomaly", "tag"
            ]):
                agents.append("dataset_intelligence")
        
        # Add metadata agent for metadata-specific queries
        if "metadata" in self._agents:
            if any(kw in query_lower for kw in [
                "metadata", "title", "description", "category", "duration"
            ]):
                agents.append("metadata")
        
        # Add pattern agent for pattern analysis
        if "pattern" in self._agents:
            if any(kw in query_lower for kw in [
                "pattern", "trend", "behavior", "watch", "engagement"
            ]):
                agents.append("pattern")
        
        # Add tag agent for tagging requests
        if "tag_suggestion" in self._agents:
            if any(kw in query_lower for kw in [
                "tag", "suggest", "label", "classify", "categorize"
            ]):
                agents.append("tag_suggestion")
        
        # Default to dataset intelligence if no specific match
        if not agents and "dataset_intelligence" in self._agents:
            agents.append("dataset_intelligence")
        
        return agents
    
    async def _execute_agent(
        self, 
        agent_name: str, 
        query: str,
        context: Dict[str, Any]
    ) -> TaskResult:
        """
        Execute a single agent.
        
        Args:
            agent_name: Name of the agent
            query: The query to execute
            context: Execution context
            
        Returns:
            TaskResult with execution details
        """
        start_time = datetime.now()
        
        try:
            agent = self._agents[agent_name]
            result = await agent.run(query, context)
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            return TaskResult(
                task_id=f"{agent_name}_{start_time.timestamp()}",
                status=TaskStatus.COMPLETED,
                agent_name=agent_name,
                result=result,
                execution_time_ms=execution_time
            )
            
        except Exception as e:
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds() * 1000
            
            logger.error(f"Agent {agent_name} failed: {e}")
            
            return TaskResult(
                task_id=f"{agent_name}_{start_time.timestamp()}",
                status=TaskStatus.FAILED,
                agent_name=agent_name,
                error=str(e),
                execution_time_ms=execution_time
            )
    
    def _aggregate_results(
        self, 
        query: str, 
        results: List[TaskResult]
    ) -> str:
        """
        Aggregate results from multiple agents into a final response.
        
        Args:
            query: Original query
            results: List of task results
            
        Returns:
            Aggregated response string
        """
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        if not successful_results:
            errors = "; ".join([f"{r.agent_name}: {r.error}" for r in failed_results])
            return f"All agents failed to process the query. Errors: {errors}"
        
        # Combine successful results
        response_parts = []
        
        for result in successful_results:
            if result.result:
                # Handle different result types
                if isinstance(result.result, dict):
                    if "response" in result.result:
                        response_parts.append(result.result["response"])
                    elif "summary" in result.result:
                        response_parts.append(result.result["summary"])
                    else:
                        response_parts.append(str(result.result))
                elif isinstance(result.result, str):
                    response_parts.append(result.result)
                else:
                    response_parts.append(str(result.result))
        
        if len(response_parts) == 1:
            return response_parts[0]
        
        # Multi-agent response
        combined = "\n\n---\n\n".join(response_parts)
        return f"## Analysis Results\n\n{combined}"
    
    def get_available_agents(self) -> List[str]:
        """
        Get list of available agent names.
        
        Returns:
            List of agent names
        """
        return list(self._agents.keys())
    
    async def run_single_agent(
        self,
        agent_name: str,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> TaskResult:
        """
        Run a single specific agent.
        
        Args:
            agent_name: Name of the agent to run
            query: The query to execute
            context: Optional context
            
        Returns:
            TaskResult from the agent
        """
        await self.initialize()
        
        if agent_name not in self._agents:
            available = ", ".join(self._agents.keys())
            raise ValueError(
                f"Agent '{agent_name}' not available. Available: {available}"
            )
        
        return await self._execute_agent(agent_name, query, context or {})
