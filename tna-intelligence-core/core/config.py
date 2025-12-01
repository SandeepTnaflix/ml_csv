"""
Configuration Management System
===============================

Provides a centralized, hierarchical configuration system that:
- Loads from YAML files
- Supports environment variable overrides
- Enables hot-reloading
- Provides typed access to configuration values

Usage:
    from core.config import get_config
    
    config = get_config()
    model_name = config.model.llm.model_name
"""

import os
from pathlib import Path
from typing import Any, Optional, Dict
from functools import lru_cache

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# ============================================================================
# Configuration Models
# ============================================================================

class LLMConfig(BaseModel):
    """LLM model configuration."""
    provider: str = "huggingface"
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"
    device: str = "auto"
    quantization: str = "4bit"
    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""
    provider: str = "sentence-transformers"
    model_name: str = "all-MiniLM-L6-v2"
    device: str = "auto"
    batch_size: int = 32
    normalize: bool = True


class ModelConfig(BaseModel):
    """Combined model configuration."""
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


class ChromaConfig(BaseModel):
    """ChromaDB configuration."""
    persist_directory: str = "./data/chroma"
    collection_name: str = "tna_embeddings"


class LanceDBConfig(BaseModel):
    """LanceDB configuration."""
    uri: str = "./data/lancedb"
    table_name: str = "tna_embeddings"


class MilvusConfig(BaseModel):
    """Milvus configuration."""
    host: str = "localhost"
    port: int = 19530
    collection_name: str = "tna_embeddings"


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""
    provider: str = "chroma"
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    lancedb: LanceDBConfig = Field(default_factory=LanceDBConfig)
    milvus: MilvusConfig = Field(default_factory=MilvusConfig)


class ClickHouseConfig(BaseModel):
    """ClickHouse connector configuration."""
    host: str = "localhost"
    port: int = 8123
    database: str = "tnaflix"
    user: str = "default"
    password: str = ""
    secure: bool = False
    pool_size: int = 10
    timeout: int = 30
    max_rows_per_query: int = 100000
    use_numpy: bool = True


class MySQLConfig(BaseModel):
    """MySQL connector configuration."""
    host: str = "localhost"
    port: int = 3306
    database: str = "tnaflix"
    user: str = "root"
    password: str = ""
    charset: str = "utf8mb4"
    pool_size: int = 10
    pool_recycle: int = 3600


class NextcloudConfig(BaseModel):
    """Nextcloud connector configuration."""
    url: str = ""
    username: str = ""
    password: str = ""
    root_path: str = "/tna-data"


class GitHubConfig(BaseModel):
    """GitHub connector configuration."""
    token: str = ""
    org: str = ""
    repo: str = ""


class ConnectorsConfig(BaseModel):
    """All connector configurations."""
    clickhouse: ClickHouseConfig = Field(default_factory=ClickHouseConfig)
    mysql: MySQLConfig = Field(default_factory=MySQLConfig)
    nextcloud: NextcloudConfig = Field(default_factory=NextcloudConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)


class RetrieverConfig(BaseModel):
    """RAG retriever configuration."""
    top_k: int = 5
    similarity_threshold: float = 0.7
    rerank: bool = True


class GeneratorConfig(BaseModel):
    """RAG generator configuration."""
    max_context_length: int = 4096
    include_sources: bool = True


class RAGConfig(BaseModel):
    """RAG pipeline configuration."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)


class RedisConfig(BaseModel):
    """Redis cache configuration."""
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str = ""
    ttl: int = 3600


class DiskCacheConfig(BaseModel):
    """Disk cache configuration."""
    directory: str = "./data/cache"
    size_limit: int = 10737418240  # 10GB


class CacheConfig(BaseModel):
    """Cache configuration."""
    enabled: bool = True
    provider: str = "disk"
    redis: RedisConfig = Field(default_factory=RedisConfig)
    disk: DiskCacheConfig = Field(default_factory=DiskCacheConfig)


class AgentDefinition(BaseModel):
    """Individual agent configuration."""
    enabled: bool = True
    description: str = ""
    max_iterations: int = 5
    tools: list[str] = Field(default_factory=list)


class AgentsConfig(BaseModel):
    """All agent configurations."""
    dataset_intelligence: AgentDefinition = Field(default_factory=AgentDefinition)
    metadata: AgentDefinition = Field(default_factory=AgentDefinition)
    pattern: AgentDefinition = Field(default_factory=AgentDefinition)
    tag_suggestion: AgentDefinition = Field(default_factory=AgentDefinition)
    synonym_cluster: AgentDefinition = Field(default_factory=AgentDefinition)


class IndexingConfig(BaseModel):
    """Indexing configuration."""
    batch_size: int = 1000
    max_workers: int = 4
    materialized_views: list[str] = Field(default_factory=list)
    embedding_index: dict = Field(default_factory=dict)


class APIConfig(BaseModel):
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    cors_origins: list[str] = Field(default_factory=list)
    rate_limit: int = 100


class LoggingConfig(BaseModel):
    """Logging configuration."""
    format: str = "json"
    level: str = "INFO"
    file: str = "./logs/tna-intelligence.log"
    max_size: int = 104857600
    backup_count: int = 5


class FeaturesConfig(BaseModel):
    """Feature flags."""
    async_ingestion: bool = True
    query_caching: bool = True
    result_caching: bool = True
    auto_reindex: bool = False
    gpu_acceleration: bool = True


class AppConfig(BaseModel):
    """Application metadata."""
    name: str = "TNA Intelligence Core"
    version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"


# ============================================================================
# Main Configuration Class
# ============================================================================

class Config(BaseModel):
    """
    Root configuration model for TNA Intelligence Core.
    
    All configuration values are accessible via dot notation:
        config.model.llm.model_name
        config.connectors.clickhouse.host
    """
    
    app: AppConfig = Field(default_factory=AppConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    connectors: ConnectorsConfig = Field(default_factory=ConnectorsConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file
            
        Returns:
            Config instance with loaded values
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
            
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
            
        return cls.model_validate(data or {})
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """
        Create configuration from a dictionary.
        
        Args:
            data: Configuration dictionary
            
        Returns:
            Config instance
        """
        return cls.model_validate(data)
    
    def to_yaml(self, path: str | Path) -> None:
        """
        Save configuration to a YAML file.
        
        Args:
            path: Path to save the configuration
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)
    
    def get_nested(self, key: str, default: Any = None) -> Any:
        """
        Get a nested configuration value using dot notation.
        
        Args:
            key: Dot-separated key path (e.g., "model.llm.model_name")
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        parts = key.split('.')
        value = self
        
        for part in parts:
            if hasattr(value, part):
                value = getattr(value, part)
            elif isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default
                
        return value


# ============================================================================
# Configuration Loader
# ============================================================================

class ConfigLoader:
    """
    Configuration loader with environment variable support.
    
    Hierarchy (highest priority first):
    1. Environment variables (TNA_*)
    2. Local configuration file (config/local.yaml)
    3. Default configuration file (config/default.yaml)
    """
    
    ENV_PREFIX = "TNA_"
    
    def __init__(self, config_dir: str | Path = None):
        """
        Initialize the configuration loader.
        
        Args:
            config_dir: Directory containing configuration files
        """
        if config_dir is None:
            # Default to config directory relative to this file
            config_dir = Path(__file__).parent.parent / "config"
        self.config_dir = Path(config_dir)
        
    def load(self) -> Config:
        """
        Load configuration from files and environment.
        
        Returns:
            Merged configuration
        """
        # Start with defaults
        config_data = {}
        
        # Load default configuration
        default_path = self.config_dir / "default.yaml"
        if default_path.exists():
            with open(default_path, 'r') as f:
                config_data = yaml.safe_load(f) or {}
        
        # Override with local configuration
        local_path = self.config_dir / "local.yaml"
        if local_path.exists():
            with open(local_path, 'r') as f:
                local_data = yaml.safe_load(f) or {}
                config_data = self._deep_merge(config_data, local_data)
        
        # Override with environment variables
        env_overrides = self._load_env_vars()
        config_data = self._deep_merge(config_data, env_overrides)
        
        return Config.from_dict(config_data)
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """
        Deep merge two dictionaries.
        
        Args:
            base: Base dictionary
            override: Override dictionary
            
        Returns:
            Merged dictionary
        """
        result = base.copy()
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
                
        return result
    
    def _load_env_vars(self) -> Dict:
        """
        Load configuration from environment variables.
        
        Environment variables should be prefixed with TNA_ and use
        double underscores for nesting:
            TNA_MODEL__LLM__MODEL_NAME -> model.llm.model_name
            
        Returns:
            Dictionary of environment variable overrides
        """
        overrides = {}
        
        for key, value in os.environ.items():
            if not key.startswith(self.ENV_PREFIX):
                continue
                
            # Remove prefix and convert to nested dict
            config_key = key[len(self.ENV_PREFIX):].lower()
            parts = config_key.split('__')
            
            # Build nested structure
            current = overrides
            for part in parts[:-1]:
                if part not in current:
                    current[part] = {}
                current = current[part]
            
            # Set the value (attempt type conversion)
            current[parts[-1]] = self._convert_value(value)
            
        return overrides
    
    def _convert_value(self, value: str) -> Any:
        """
        Convert string value to appropriate type.
        
        Args:
            value: String value from environment
            
        Returns:
            Converted value
        """
        # Boolean
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # Integer
        try:
            return int(value)
        except ValueError:
            pass
        
        # Float
        try:
            return float(value)
        except ValueError:
            pass
        
        # List (comma-separated)
        if ',' in value:
            return [v.strip() for v in value.split(',')]
        
        return value


# ============================================================================
# Global Configuration Access
# ============================================================================

_config: Optional[Config] = None


def get_config(reload: bool = False) -> Config:
    """
    Get the global configuration instance.
    
    This is the primary way to access configuration throughout the application.
    The configuration is loaded once and cached for subsequent calls.
    
    Args:
        reload: Force reload of configuration
        
    Returns:
        Global Config instance
        
    Usage:
        from core.config import get_config
        
        config = get_config()
        host = config.connectors.clickhouse.host
    """
    global _config
    
    if _config is None or reload:
        loader = ConfigLoader()
        _config = loader.load()
        
    return _config


def set_config(config: Config) -> None:
    """
    Set the global configuration instance.
    
    Useful for testing or programmatic configuration.
    
    Args:
        config: Config instance to set as global
    """
    global _config
    _config = config
