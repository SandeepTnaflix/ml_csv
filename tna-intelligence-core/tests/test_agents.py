"""
Agent Tests
===========

Tests for the agent implementations.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock

# Skip tests if dependencies not installed
pytest.importorskip("pydantic")


class TestDatasetIntelligenceAgent:
    """Tests for DatasetIntelligenceAgent."""
    
    @pytest.fixture
    def mock_config(self):
        """Create mock configuration."""
        from core.config import Config
        return Config()
    
    @pytest.fixture
    def mock_llm(self):
        """Create mock LLM."""
        llm = MagicMock()
        llm.is_loaded = True
        llm.load = AsyncMock()
        llm.chat = AsyncMock(return_value=MagicMock(
            text="Test response",
            metadata={},
            usage={}
        ))
        return llm
    
    @pytest.mark.asyncio
    async def test_agent_initialization(self, mock_config, mock_llm):
        """Test agent can be initialized."""
        from agents.dataset_intelligence import DatasetIntelligenceAgent
        
        agent = DatasetIntelligenceAgent(
            config=mock_config,
            llm=mock_llm
        )
        
        await agent.initialize()
        
        assert agent._initialized
        assert len(agent._tools) > 0
    
    @pytest.mark.asyncio
    async def test_agent_run(self, mock_config, mock_llm):
        """Test agent can run a query."""
        from agents.dataset_intelligence import DatasetIntelligenceAgent
        
        agent = DatasetIntelligenceAgent(
            config=mock_config,
            llm=mock_llm
        )
        
        result = await agent.run(
            query="Analyze video patterns",
            context={"video_id": 12345}
        )
        
        assert result is not None
        assert result.query == "Analyze video patterns"
    
    @pytest.mark.asyncio
    async def test_agent_tools(self, mock_config, mock_llm):
        """Test agent tools are registered."""
        from agents.dataset_intelligence import DatasetIntelligenceAgent
        
        agent = DatasetIntelligenceAgent(
            config=mock_config,
            llm=mock_llm
        )
        
        await agent.initialize()
        
        tools = agent.list_tools()
        
        assert "query_metadata" in tools
        assert "query_patterns" in tools
        assert "suggest_tags" in tools


class TestBaseAgent:
    """Tests for BaseAgent."""
    
    @pytest.mark.asyncio
    async def test_tool_registration(self):
        """Test tool registration."""
        from agents.base import Tool
        
        tool = Tool(
            name="test_tool",
            description="A test tool",
            parameters={"arg1": {"type": "string"}},
            required=["arg1"],
            func=lambda arg1: f"Result: {arg1}"
        )
        
        assert tool.name == "test_tool"
        
        result = await tool.execute(arg1="test")
        assert result == "Result: test"
