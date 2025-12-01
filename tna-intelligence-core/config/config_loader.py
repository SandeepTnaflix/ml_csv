"""
Configuration loader and validator for TNA Intelligence Core.

This module handles loading configuration from YAML files with environment
variable substitution and validation using Pydantic.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class ModelConfig(BaseModel):
    """Model configuration."""
    provider: str = "local"
    name: str
    path: Optional[str] = None
    device: str = "cuda"
    quantization: Optional[str] = None
    max_length: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9
    lora_path: Optional[str] = None


class DatabaseConfig(BaseModel):
    """Database connection configuration."""
    host: str
    port: int
    database: str
    user: str
    password: str = ""
    pool_size: int = 10
    pool_recycle: int = 3600
    charset: Optional[str] = "utf8mb4"
    compression: Optional[bool] = False


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""
    backend: str = "chroma"
    path: str = "./data/vector_db"
    collection_name: str = "tnaflix_embeddings"
    chroma: Optional[Dict[str, Any]] = None
    lancedb: Optional[Dict[str, Any]] = None
    milvus: Optional[Dict[str, Any]] = None


class EmbeddingsConfig(BaseModel):
    """Embeddings configuration."""
    model: str
    device: str = "cuda"
    batch_size: int = 32
    max_length: int = 512
    normalize: bool = True
    cache_folder: str = "./models/embeddings"


class RAGConfig(BaseModel):
    """RAG pipeline configuration."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    score_threshold: float = 0.7
    rerank: bool = True
    rerank_model: Optional[str] = None
    max_context_length: int = 2048


class AgentConfig(BaseModel):
    """Agent configuration."""
    enabled: bool = True
    max_iterations: int = 10
    max_tokens: int = 2048
    temperature: float = 0.3
    tools: Optional[list[str]] = None
    batch_size: Optional[int] = None
    confidence_threshold: Optional[float] = None


class APIConfig(BaseModel):
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    reload: bool = False
    auth_enabled: bool = True
    secret_key: str
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    rate_limit: str = "100/minute"
    cors: Optional[Dict[str, Any]] = None


class CacheConfig(BaseModel):
    """Cache configuration."""
    enabled: bool = True
    backend: str = "redis"
    ttl: int = 3600
    max_size: int = 1000
    key_prefix: str = "tna_intel:"


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    format: str = "json"
    output: str = "both"
    file_path: str = "./data/logs/app.log"
    rotation: str = "100 MB"
    retention: str = "30 days"


class Config(BaseModel):
    """Main configuration model."""
    model: ModelConfig
    databases: Dict[str, DatabaseConfig]
    vector_store: VectorStoreConfig
    embeddings: EmbeddingsConfig
    rag: RAGConfig
    agents: Dict[str, AgentConfig]
    api: APIConfig
    cache: CacheConfig
    logging: LoggingConfig
    pipelines: Optional[Dict[str, Any]] = None
    monitoring: Optional[Dict[str, Any]] = None
    external: Optional[Dict[str, Any]] = None
    performance: Optional[Dict[str, Any]] = None

    @field_validator('api')
    @classmethod
    def validate_secret_key(cls, v: APIConfig) -> APIConfig:
        """Validate that secret key is not default in production."""
        if v.secret_key == "change-this-secret-key-in-production":
            env = os.getenv("ENVIRONMENT", "development")
            if env == "production":
                raise ValueError(
                    "Default secret key detected in production environment. "
                    "Please set API_SECRET_KEY environment variable."
                )
        return v


def _substitute_env_vars(data: Union[Dict, str, Any]) -> Union[Dict, str, Any]:
    """
    Recursively substitute environment variables in configuration.
    
    Supports syntax: ${VAR_NAME:default_value}
    
    Args:
        data: Configuration data (dict, string, or other)
        
    Returns:
        Data with environment variables substituted
    """
    if isinstance(data, dict):
        return {key: _substitute_env_vars(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [_substitute_env_vars(item) for item in data]
    elif isinstance(data, str):
        # Pattern: ${VAR_NAME:default_value} or ${VAR_NAME}
        pattern = r'\$\{([^:}]+)(?::([^}]*))?\}'
        
        def replace(match):
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            value = os.getenv(var_name, default)
            
            # Try to convert to appropriate type
            if value.lower() in ('true', 'false'):
                return value.lower() == 'true'
            try:
                return int(value)
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return value
        
        result = re.sub(pattern, lambda m: str(replace(m)), data)
        
        # Handle type conversion for standalone values
        if result.lower() == 'true':
            return True
        elif result.lower() == 'false':
            return False
        try:
            return int(result)
        except ValueError:
            try:
                return float(result)
            except ValueError:
                return result
    else:
        return data


def load_yaml(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Dictionary containing configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_data = yaml.safe_load(f)
    
    return config_data


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    validate: bool = True
) -> Config:
    """
    Load and validate configuration.
    
    Args:
        config_path: Path to config file. If None, uses default location
        validate: Whether to validate config with Pydantic
        
    Returns:
        Validated Config object
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If configuration is invalid
    """
    # Default config path
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    
    # Load YAML
    config_data = load_yaml(config_path)
    
    # Substitute environment variables
    config_data = _substitute_env_vars(config_data)
    
    # Validate if requested
    if validate:
        try:
            config = Config(**config_data)
            return config
        except Exception as e:
            raise ValueError(f"Configuration validation failed: {e}")
    
    return config_data


def get_config() -> Config:
    """
    Get configuration (convenience function).
    
    Returns:
        Validated Config object
    """
    return load_config()


# Global config instance (lazy loaded)
_config_instance: Optional[Config] = None


def get_global_config() -> Config:
    """
    Get global configuration instance (singleton).
    
    Returns:
        Global Config object
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = load_config()
    return _config_instance


def reload_config() -> Config:
    """
    Reload configuration from disk.
    
    Returns:
        Newly loaded Config object
    """
    global _config_instance
    _config_instance = load_config()
    return _config_instance


if __name__ == "__main__":
    # Test configuration loading
    try:
        config = load_config()
        print("✅ Configuration loaded successfully")
        print(f"Model: {config.model.name}")
        print(f"Vector Store: {config.vector_store.backend}")
        print(f"API Port: {config.api.port}")
    except Exception as e:
        print(f"❌ Configuration error: {e}")
