"""
Configuration schema validation for TNA Intelligence Core.
Ensures all configuration values are valid and type-checked.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field, validator
from pathlib import Path


class ModelConfig(BaseModel):
    """Model configuration schema."""
    provider: Literal["mistral", "phi3", "qwen"] = "mistral"
    model_name: str = Field(..., description="Model identifier/path")
    device: Literal["cuda", "cpu", "auto"] = "cuda"
    quantization: Literal["none", "4bit", "8bit"] = "none"
    max_tokens: int = Field(2048, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    use_function_calling: bool = True


class EmbeddingConfig(BaseModel):
    """Embedding engine configuration schema."""
    provider: Literal["sentence-transformers", "openai", "huggingface"] = "sentence-transformers"
    model_name: str
    device: Literal["cuda", "cpu"] = "cpu"
    batch_size: int = Field(32, ge=1, le=256)


class VectorStoreConfig(BaseModel):
    """Vector database configuration schema."""
    provider: Literal["chroma", "lancedb", "milvus"] = "chroma"
    persist_directory: str = "./data/vector_db"
    collection_name: str = "tna_intelligence"
    distance_metric: Literal["cosine", "euclidean", "dot"] = "cosine"

    @validator("persist_directory")
    def validate_directory(cls, v):
        """Ensure directory path is valid."""
        Path(v).parent.mkdir(parents=True, exist_ok=True)
        return v


class ClickHouseConfig(BaseModel):
    """ClickHouse connector configuration."""
    enabled: bool = True
    host: str = "localhost"
    port: int = Field(8123, ge=1, le=65535)
    database: str
    user: str = "default"
    password: str = ""
    use_native: bool = True
    timeout: int = Field(30, ge=1)
    max_pool_size: int = Field(10, ge=1)


class MySQLConfig(BaseModel):
    """MySQL connector configuration."""
    enabled: bool = True
    host: str = "localhost"
    port: int = Field(3306, ge=1, le=65535)
    database: str
    user: str = "root"
    password: str = ""
    pool_size: int = Field(10, ge=1)
    max_overflow: int = Field(20, ge=0)


class NextcloudConfig(BaseModel):
    """Nextcloud connector configuration."""
    enabled: bool = False
    url: str = ""
    username: str = ""
    password: str = ""
    timeout: int = Field(30, ge=1)


class GitHubConfig(BaseModel):
    """GitHub connector configuration."""
    enabled: bool = False
    token: str = ""
    organization: str = ""
    timeout: int = Field(30, ge=1)


class ConnectorsConfig(BaseModel):
    """All connector configurations."""
    clickhouse: ClickHouseConfig
    mysql: MySQLConfig
    nextcloud: NextcloudConfig
    github: GitHubConfig


class RAGConfig(BaseModel):
    """RAG pipeline configuration."""
    chunk_size: int = Field(512, ge=64, le=2048)
    chunk_overlap: int = Field(50, ge=0, le=256)
    top_k: int = Field(5, ge=1, le=50)
    similarity_threshold: float = Field(0.7, ge=0.0, le=1.0)
    enable_cache: bool = True
    cache_ttl: int = Field(3600, ge=1)


class IndexingConfig(BaseModel):
    """Batch indexing configuration."""
    batch_size: int = Field(1000, ge=1, le=10000)
    workers: int = Field(4, ge=1, le=32)
    enable_parallel: bool = True
    checkpoint_interval: int = Field(10000, ge=1)


class DatasetIntelligenceAgentConfig(BaseModel):
    """Dataset Intelligence Agent configuration."""
    enabled: bool = True
    max_iterations: int = Field(10, ge=1, le=50)
    enable_function_calling: bool = True
    enable_rag: bool = True


class AgentsConfig(BaseModel):
    """All agent configurations."""
    dataset_intelligence: DatasetIntelligenceAgentConfig
    metadata_agent: dict = {}
    pattern_agent: dict = {}
    tag_suggestion_agent: dict = {}


class APIConfig(BaseModel):
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = Field(8000, ge=1, le=65535)
    workers: int = Field(4, ge=1)
    enable_cors: bool = True
    cors_origins: list = ["*"]
    rate_limit: int = Field(100, ge=1)


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "text"] = "json"
    file: str = "./logs/tna_intelligence.log"
    max_bytes: int = Field(10485760, ge=1024)  # 10MB
    backup_count: int = Field(5, ge=1)


class PerformanceConfig(BaseModel):
    """Performance configuration."""
    enable_async: bool = True
    max_concurrent_requests: int = Field(100, ge=1)
    request_timeout: int = Field(300, ge=1)
    enable_profiling: bool = False


class TNAIntelligenceConfig(BaseModel):
    """Root configuration schema for TNA Intelligence Core."""
    model: ModelConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    connectors: ConnectorsConfig
    rag: RAGConfig
    indexing: IndexingConfig
    agents: AgentsConfig
    api: APIConfig
    logging: LoggingConfig
    performance: PerformanceConfig

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TNAIntelligenceConfig":
        """Load configuration from YAML file."""
        import yaml
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return self.dict()
