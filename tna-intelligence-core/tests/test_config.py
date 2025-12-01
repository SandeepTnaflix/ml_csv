"""
Configuration Tests
===================

Tests for the configuration system.
"""

import pytest
import tempfile
from pathlib import Path


class TestConfig:
    """Tests for configuration management."""
    
    def test_default_config(self):
        """Test default configuration values."""
        from core.config import Config
        
        config = Config()
        
        assert config.app.name == "TNA Intelligence Core"
        assert config.model.llm.provider == "huggingface"
        assert config.vector_store.provider == "chroma"
    
    def test_config_from_dict(self):
        """Test creating config from dictionary."""
        from core.config import Config
        
        data = {
            "app": {"name": "Custom App"},
            "model": {
                "llm": {"provider": "openai", "model_name": "gpt-4"}
            }
        }
        
        config = Config.from_dict(data)
        
        assert config.app.name == "Custom App"
        assert config.model.llm.provider == "openai"
    
    def test_config_from_yaml(self):
        """Test loading config from YAML."""
        from core.config import Config
        
        yaml_content = """
app:
  name: "Test App"
  version: "1.0.0"
model:
  llm:
    provider: "mistral"
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            f.flush()
            
            config = Config.from_yaml(f.name)
            
            assert config.app.name == "Test App"
            assert config.model.llm.provider == "mistral"
    
    def test_config_get_nested(self):
        """Test getting nested configuration values."""
        from core.config import Config
        
        config = Config()
        
        result = config.get_nested("model.llm.provider")
        assert result == "huggingface"
        
        result = config.get_nested("nonexistent.key", default="default")
        assert result == "default"


class TestConfigLoader:
    """Tests for ConfigLoader."""
    
    def test_deep_merge(self):
        """Test deep merge of configurations."""
        from core.config import ConfigLoader
        
        loader = ConfigLoader()
        
        base = {"a": {"b": 1, "c": 2}, "d": 3}
        override = {"a": {"b": 10}, "e": 5}
        
        result = loader._deep_merge(base, override)
        
        assert result["a"]["b"] == 10
        assert result["a"]["c"] == 2
        assert result["d"] == 3
        assert result["e"] == 5
    
    def test_value_conversion(self):
        """Test environment variable value conversion."""
        from core.config import ConfigLoader
        
        loader = ConfigLoader()
        
        assert loader._convert_value("true") == True
        assert loader._convert_value("false") == False
        assert loader._convert_value("123") == 123
        assert loader._convert_value("1.5") == 1.5
        assert loader._convert_value("a,b,c") == ["a", "b", "c"]
        assert loader._convert_value("hello") == "hello"
