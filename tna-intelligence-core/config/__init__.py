"""
Configuration management for TNA Intelligence Core.
"""

from pathlib import Path
from typing import Optional
import yaml
from .schema import TNAIntelligenceConfig

_CONFIG: Optional[TNAIntelligenceConfig] = None
_CONFIG_PATH = Path(__file__).parent / "default.yaml"


def load_config(config_path: Optional[str] = None) -> TNAIntelligenceConfig:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file. If None, uses default.yaml
        
    Returns:
        Validated configuration object
    """
    global _CONFIG
    
    if config_path is None:
        config_path = str(_CONFIG_PATH)
    
    _CONFIG = TNAIntelligenceConfig.from_yaml(config_path)
    return _CONFIG


def get_config() -> TNAIntelligenceConfig:
    """
    Get current configuration instance.
    
    Returns:
        Current configuration object
        
    Raises:
        RuntimeError: If configuration not loaded
    """
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def reload_config(config_path: Optional[str] = None) -> TNAIntelligenceConfig:
    """
    Reload configuration from file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Reloaded configuration object
    """
    return load_config(config_path)
