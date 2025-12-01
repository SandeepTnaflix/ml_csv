"""
Configuration manager for loading and managing YAML-based configurations.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Model configuration."""
    provider: str = "ollama"
    model_name: str = "mistral:7b"
    model_path: Optional[str] = None
    device: str = "cpu"
    fine_tuning: Dict[str, Any] = Field(default_factory=dict)


class EmbeddingConfig(BaseModel):
    """Embedding configuration."""
    provider: str = "model"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384


class VectorDBConfig(BaseModel):
    """Vector database configuration."""
    provider: str = "chroma"
    persist_directory: str = "./data/vector_db"
    collection_name: str = "tna_intelligence"
    chroma: Dict[str, Any] = Field(default_factory=dict)
    lancedb: Dict[str, Any] = Field(default_factory=dict)
    milvus: Dict[str, Any] = Field(default_factory=dict)


class DatabaseConfig(BaseModel):
    """Database connection configuration."""
    enabled: bool = True
    host: str = "localhost"
    port: int = 8123
    database: str = "default"
    username: str = "default"
    password: str = ""
    use_native: bool = False
    connection_pool_size: int = 10
    charset: Optional[str] = None


class RAGConfig(BaseModel):
    """RAG pipeline configuration."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    similarity_threshold: float = 0.7
    batch_index_size: int = 1000


class CacheConfig(BaseModel):
    """Cache configuration."""
    enabled: bool = True
    provider: str = "memory"
    ttl: int = 3600
    redis: Dict[str, Any] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    """Agent configuration."""
    enabled: bool = True
    max_iterations: int = 10
    timeout: int = 300


class APIConfig(BaseModel):
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    log_level: str = "info"
    cors_origins: list = Field(default_factory=lambda: ["*"])


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "./logs/tna_intelligence.log"


class Config(BaseModel):
    """Main configuration model."""
    model: ModelConfig = Field(default_factory=ModelConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vector_db: VectorDBConfig = Field(default_factory=VectorDBConfig)
    databases: Dict[str, DatabaseConfig] = Field(default_factory=dict)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    agents: Dict[str, AgentConfig] = Field(default_factory=dict)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class ConfigManager:
    """
    Manages configuration loading and access.
    
    Usage:
        config = ConfigManager.load("config/config.yaml")
        model_name = config.model.model_name
    """
    
    _instance: Optional['ConfigManager'] = None
    _config: Optional[Config] = None
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to YAML configuration file
        """
        if config_path:
            self.load(config_path)
    
    @classmethod
    def load(cls, config_path: str) -> 'ConfigManager':
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            ConfigManager instance
        """
        if cls._instance is None:
            cls._instance = cls()
        
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_file, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert database configs to DatabaseConfig objects
        if 'databases' in config_dict:
            for db_name, db_config in config_dict['databases'].items():
                config_dict['databases'][db_name] = DatabaseConfig(**db_config)
        
        # Convert agent configs to AgentConfig objects
        if 'agents' in config_dict:
            for agent_name, agent_config in config_dict['agents'].items():
                config_dict['agents'][agent_name] = AgentConfig(**agent_config)
        
        cls._instance._config = Config(**config_dict)
        return cls._instance
    
    @classmethod
    def get_instance(cls) -> 'ConfigManager':
        """
        Get singleton instance.
        
        Returns:
            ConfigManager instance
        """
        if cls._instance is None:
            # Try to load from default location
            default_path = Path(__file__).parent.parent / "config" / "config.yaml"
            if default_path.exists():
                return cls.load(str(default_path))
            else:
                # Return instance with default config
                cls._instance = cls()
                cls._instance._config = Config()
        return cls._instance
    
    @property
    def config(self) -> Config:
        """
        Get current configuration.
        
        Returns:
            Config object
        """
        if self._config is None:
            self._config = Config()
        return self._config
    
    def reload(self, config_path: str) -> None:
        """
        Reload configuration from file.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.load(config_path)


# Global function for easy access
def get_config() -> Config:
    """
    Get current configuration instance.
    
    Returns:
        Config object
    """
    return ConfigManager.get_instance().config
