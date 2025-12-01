"""
TNA Intelligence Core - Core Infrastructure
============================================

This module provides the foundational infrastructure for the TNA Intelligence Core:
- Configuration management
- Component registry for swappable modules
- Agent orchestration
"""

from core.config import Config, get_config
from core.registry import Registry, get_registry
from core.orchestrator import AgentOrchestrator

__all__ = [
    "Config",
    "get_config",
    "Registry",
    "get_registry",
    "AgentOrchestrator",
]
