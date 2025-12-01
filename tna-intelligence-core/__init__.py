"""
TNA Intelligence Core
=====================

AI-powered analytics for TNAflix datasets.

A modular, swappable agent ecosystem featuring:
- Domain-specialized agents
- RAG pipelines
- Multi-database connectors
- Flexible LLM backends

Quick Start:
    from tna_intelligence_core import get_config, AgentOrchestrator
    
    config = get_config()
    orchestrator = AgentOrchestrator(config)
    
    result = await orchestrator.run("Analyze video patterns")
"""

__version__ = "0.1.0"

from core.config import Config, get_config, set_config
from core.registry import Registry, get_registry
from core.orchestrator import AgentOrchestrator

__all__ = [
    "__version__",
    "Config",
    "get_config",
    "set_config",
    "Registry",
    "get_registry",
    "AgentOrchestrator",
]
