# TNA Intelligence Core - System Architecture

## Overview

The TNA Intelligence Core is a modular, domain-specialized agent ecosystem designed for TNAflix data intelligence, analytics, and AI-powered automation. The system is built with complete modularity—every component can be swapped, upgraded, or replaced without affecting the rest of the system.

## Core Principles

1. **Modularity**: Every component is swappable via configuration
2. **Scalability**: Designed for 24M+ videos, billions of analytics rows
3. **Async-First**: All I/O operations are asynchronous
4. **Type Safety**: Full type hints for maintainability
5. **Production-Ready**: Clean, documented, testable code
6. **No Vendor Lock-in**: Open-source models, swappable backends

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         API LAYER (FastAPI)                      │
│  • RESTful endpoints                                             │
│  • WebSocket support for streaming                               │
│  • Authentication & rate limiting                                │
└────────────────┬────────────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────────────┐
│                      AGENT ORCHESTRATION                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Metadata   │  │   Pattern    │  │  Tag Suggest │          │
│  │    Agent     │  │    Agent     │  │    Agent     │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                  │                  │                  │
│  ┌──────▼──────────────────▼──────────────────▼───────┐         │
│  │         Agent Base Class & Router                  │         │
│  │  • Function calling                                 │         │
│  │  • Tool integration                                 │         │
│  │  • Context management                               │         │
│  └─────────────────────────┬───────────────────────────┘         │
└────────────────────────────┼─────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                        MODEL LAYER                               │
│  ┌─────────────────────────────────────────────────────┐         │
│  │          Model Interface (Swappable)                │         │
│  │  • Mistral 7B / Phi-3 / Qwen 2.5                    │         │
│  │  • QLoRA fine-tuning support                        │         │
│  │  • Function calling & tool use                      │         │
│  │  • Streaming responses                              │         │
│  └─────────────────────────────────────────────────────┘         │
└────────────────────────────┬─────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                      PIPELINE LAYER                              │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐     │
│  │  RAG Pipeline  │  │  Batch Index   │  │   Analytics    │     │
│  │                │  │    Pipeline    │  │    Pipeline    │     │
│  └────────┬───────┘  └────────┬───────┘  └────────┬───────┘     │
│           │                   │                   │              │
│  ┌────────▼───────────────────▼───────────────────▼────────┐    │
│  │              Pipeline Orchestrator                      │    │
│  │  • Batch processing                                     │    │
│  │  • Streaming data                                       │    │
│  │  • Error handling & retry                               │    │
│  └─────────────────────────────────────────────────────────┘    │
└────────────────────────────┬─────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                    DATA ACCESS LAYER                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │  ClickHouse  │  │    MySQL     │  │  Nextcloud   │           │
│  │  Connector   │  │  Connector   │  │  Connector   │           │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘           │
│         │                  │                  │                  │
│  ┌──────▼──────────────────▼──────────────────▼────────────┐    │
│  │          Connection Pool & Query Optimizer             │    │
│  │  • Async operations                                     │    │
│  │  • Connection pooling                                   │    │
│  │  • Query caching                                        │    │
│  │  • Batch operations                                     │    │
│  └─────────────────────────────────────────────────────────┘    │
└────────────────────────────┬─────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                      STORAGE LAYER                               │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐     │
│  │  Vector Store  │  │     Cache      │  │  File Storage  │     │
│  │  (Chroma/      │  │    (Redis)     │  │  (Nextcloud)   │     │
│  │   LanceDB)     │  │                │  │                │     │
│  └────────────────┘  └────────────────┘  └────────────────┘     │
└──────────────────────────────────────────────────────────────────┘
```

## Module Breakdown

### 1. Configuration System (`/config`)

**Purpose**: Central configuration management for all swappable components

**Components**:
- `config.yaml`: Main configuration file
- `config_loader.py`: YAML parser and validator
- Environment variable support
- Secret management

**Swappable Elements**:
- Model provider (local, API, cloud)
- Database connections
- Vector store backend
- Embedding model
- Agent configurations

### 2. Model Layer (`/models`)

**Purpose**: Unified interface for LLM interactions

**Components**:
- `base_model.py`: Abstract base class
- `local_model.py`: Local inference (vLLM, transformers)
- `api_model.py`: API-based models (OpenAI-compatible)
- `model_loader.py`: Dynamic model loading
- `lora_manager.py`: LoRA/QLoRA fine-tuning support

**Supported Models**:
- Mistral 7B Instruct
- Phi-3 Medium/Small
- Qwen 2.5 7B/14B
- Any transformers-compatible model

**Features**:
- Function calling
- Tool use
- Streaming responses
- Batch inference
- Context window management

### 3. Connectors (`/connectors`)

**Purpose**: Efficient, async data access to external systems

#### ClickHouse Connector
- Native protocol + HTTP interface
- Connection pooling
- Query batching
- Streaming large result sets
- Query optimization for 24M+ row tables

#### MySQL Connector
- Async MySQL client (aiomysql)
- Read replicas support
- Query caching
- Prepared statements
- Connection health checks

#### Nextcloud Connector
- WebDAV protocol
- File upload/download
- Chunked transfers
- OAuth2 authentication

#### GitHub Connector
- REST API + GraphQL
- Repo access
- Issue/PR management
- Webhook support

**All connectors implement**:
- `BaseConnector` interface
- Async context managers
- Automatic retry logic
- Connection pooling
- Health checks

### 4. RAG Pipeline (`/rag`)

**Purpose**: Retrieval-Augmented Generation for large-scale data

**Components**:
- `embeddings.py`: Embedding generation
  - SentenceTransformers
  - OpenAI embeddings
  - Local models (BGE, E5)
  
- `vector_store.py`: Vector database interface
  - Chroma (default, serverless)
  - LanceDB (high-scale)
  - Milvus (production)
  
- `indexer.py`: Batch indexing pipeline
  - Chunking strategies
  - Metadata extraction
  - Incremental updates
  
- `retriever.py`: Semantic search
  - Hybrid search (dense + sparse)
  - Reranking
  - Context compression

**Indexing Strategy**:
```
Videos (24M) → Chunk by metadata fields → Embed → Vector Store
                                                         ↓
Analytics (billions) → Aggregate by video → Summarize → Embed
                                                         ↓
User interactions → Pattern extraction → Embed → Store
```

### 5. Agents (`/agents`)

**Purpose**: Specialized AI agents for different tasks

**Base Agent Framework**:
- `base_agent.py`: Abstract agent class
- `agent_tools.py`: Tool definitions
- `agent_router.py`: Multi-agent orchestration
- `context_manager.py`: Conversation context

**Implemented Agents**:

#### 1. Dataset Intelligence Agent (MVP)
- **Input**: video_id or dataset name
- **Output**: Summaries, patterns, anomalies, suggested tags
- **Tools**: 
  - `query_video_metadata(video_id)`
  - `query_view_patterns(video_id, timerange)`
  - `query_heatmap_data(video_id)`
  - `analyze_correlations(data)`
  - `suggest_tags(context)`

#### 2. Metadata Agent
- Video metadata CRUD
- Bulk operations
- Data validation
- Schema evolution

#### 3. Pattern Analysis Agent
- View pattern analysis
- Heatmap interpretation
- Anomaly detection
- Trend identification

#### 4. Tag Suggestion Agent
- Context-aware tagging
- Synonym clustering
- Multi-language support
- Confidence scoring

#### 5. Synonym Cluster Agent
- Tag deduplication
- Semantic similarity
- Cluster visualization
- Merge recommendations

### 6. Pipelines (`/pipelines`)

**Purpose**: Orchestrated workflows for batch operations

**Components**:
- `batch_indexer.py`: Bulk data indexing
- `analytics_pipeline.py`: Daily analytics processing
- `tag_generation_pipeline.py`: Automated tagging
- `quality_check_pipeline.py`: Data validation

**Features**:
- Checkpointing
- Resume from failure
- Parallel processing
- Progress tracking

### 7. API Layer (`/api`)

**Purpose**: RESTful API for external access

**Endpoints**:
```
POST   /api/v1/agent/query          # Query any agent
POST   /api/v1/dataset/analyze      # Analyze dataset
GET    /api/v1/video/{id}/insights  # Get video insights
POST   /api/v1/tags/suggest         # Tag suggestions
GET    /api/v1/patterns/{video_id}  # View patterns
WS     /api/v1/stream               # Streaming responses
```

**Features**:
- FastAPI framework
- Async request handling
- API key authentication
- Rate limiting
- Request validation (Pydantic)
- OpenAPI docs

### 8. Scripts (`/scripts`)

**Purpose**: Utility scripts for operations

- `setup_db.py`: Initialize databases
- `index_videos.py`: Bulk indexing
- `train_lora.py`: Fine-tune models
- `benchmark.py`: Performance testing
- `export_data.py`: Data export utilities

## Data Flow Examples

### Example 1: Video Insights Query

```
User Request: "Analyze video ID 123456"
    ↓
API Layer (/api/v1/video/123456/insights)
    ↓
Dataset Intelligence Agent
    ↓
Tools:
  1. query_video_metadata(123456) → MySQL Connector
  2. query_view_patterns(123456) → ClickHouse Connector
  3. query_heatmap_data(123456) → ClickHouse Connector
    ↓
RAG Pipeline:
  1. Retrieve similar video patterns from Vector Store
  2. Retrieve domain knowledge embeddings
    ↓
Model Layer:
  1. Generate analysis with retrieved context
  2. Suggest tags based on patterns
  3. Identify anomalies
    ↓
Response: {
  "summary": "...",
  "patterns": [...],
  "suggested_tags": [...],
  "anomalies": [...],
  "recommendations": [...]
}
```

### Example 2: Batch Indexing

```
Nightly Job: Index new videos
    ↓
Batch Indexer Pipeline
    ↓
1. Query new videos from MySQL (last 24h)
    ↓
2. For each batch (1000 videos):
   - Fetch metadata
   - Fetch view aggregates from ClickHouse
   - Generate embeddings
   - Store in Vector DB
    ↓
3. Update index status
    ↓
4. Generate summary report
```

## Technology Stack

### Core
- **Python**: 3.10+
- **Async Framework**: asyncio, aiohttp
- **Type Checking**: mypy, pydantic

### Models
- **Inference**: vLLM, transformers, llama.cpp
- **Fine-tuning**: PEFT (LoRA/QLoRA), bitsandbytes
- **Embeddings**: sentence-transformers, BGE, E5

### Databases
- **ClickHouse**: clickhouse-driver, httpx
- **MySQL**: aiomysql, asyncmy
- **Vector DB**: chromadb, lancedb

### API
- **Web Framework**: FastAPI
- **Validation**: Pydantic v2
- **Auth**: FastAPI-Users

### Utilities
- **Config**: PyYAML, python-dotenv
- **Logging**: structlog
- **Monitoring**: prometheus-client

## Configuration System

### config.yaml Structure

```yaml
# Model Configuration
model:
  provider: "local"  # local, api, cloud
  name: "mistral-7b-instruct-v0.2"
  device: "cuda"
  quantization: "4bit"
  lora_path: null

# Database Connections
databases:
  mysql:
    host: "localhost"
    port: 3306
    database: "tnaflix"
    pool_size: 10
  
  clickhouse:
    host: "localhost"
    port: 9000
    database: "analytics"
    pool_size: 20

# Vector Store
vector_store:
  backend: "chroma"  # chroma, lancedb, milvus
  path: "./data/vector_db"
  embedding_model: "BAAI/bge-large-en-v1.5"

# Embeddings
embeddings:
  model: "BAAI/bge-large-en-v1.5"
  device: "cuda"
  batch_size: 32

# RAG Configuration
rag:
  chunk_size: 512
  chunk_overlap: 50
  top_k: 5
  rerank: true

# Agents
agents:
  dataset_intelligence:
    enabled: true
    max_iterations: 10
  tag_suggestion:
    enabled: true
    confidence_threshold: 0.7

# API
api:
  host: "0.0.0.0"
  port: 8000
  auth_enabled: true
  rate_limit: "100/minute"
```

## Scalability Considerations

### Handling 24M+ Videos

1. **Indexing Strategy**:
   - Batch indexing (1000 videos/batch)
   - Incremental updates only
   - Partition by date/category
   - Aggregate before embedding

2. **Query Optimization**:
   - Pre-computed aggregates in ClickHouse
   - Materialized views
   - Query result caching (Redis)
   - Connection pooling

3. **Vector Store**:
   - Hierarchical indexing
   - Quantization (PQ, SQ)
   - Sharding by category
   - Lazy loading

4. **Memory Management**:
   - Streaming query results
   - Generator-based processing
   - Chunked embeddings
   - Disk-based vector stores

### Latency Targets

- **Simple query** (cached): < 100ms
- **RAG query** (with retrieval): < 2s
- **Complex analysis**: < 10s
- **Batch operations**: Throughput > 1000 videos/min

## Security Considerations

1. **Authentication**: API keys, OAuth2
2. **Authorization**: Role-based access control
3. **Data Privacy**: PII masking, audit logs
4. **Secrets**: Environment variables, vault
5. **Rate Limiting**: Per-user, per-endpoint

## Deployment Architecture

### Development
- Docker Compose
- Local models
- SQLite for testing

### Production
- Kubernetes
- Model serving: vLLM on GPU pods
- Database: Managed MySQL, ClickHouse cluster
- Vector DB: Milvus cluster
- Cache: Redis cluster
- Load balancer + API gateway

## Monitoring & Observability

1. **Metrics**: Prometheus + Grafana
2. **Logging**: Structured logs (JSON)
3. **Tracing**: OpenTelemetry
4. **Alerting**: PagerDuty integration

## Future Extensions

1. **Vision Models**: CLIP for thumbnail analysis
2. **Audio Analysis**: Whisper for transcription
3. **Recommendation Engine**: Collaborative filtering + embeddings
4. **A/B Testing Framework**: Experiment tracking
5. **Multi-modal RAG**: Images + text + metadata
6. **Real-time Analytics**: Streaming pipelines
7. **Auto-labeling Pipeline**: Active learning
8. **Synthetic Data Generation**: Dataset augmentation

## Next Steps

1. ✅ Architecture design
2. ✅ Folder scaffold
3. → Implement configuration system
4. → Build database connectors
5. → Create RAG pipeline
6. → Implement Dataset Intelligence Agent
7. → Add API layer
8. → Write tests
9. → Create deployment configs
10. → Documentation and examples
