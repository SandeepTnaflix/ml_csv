# TNA Intelligence Core - System Architecture

## Overview
A modular, domain-specialized agent ecosystem for TNAflix that enables intelligent analysis of large-scale datasets (24M+ videos, billions of view rows) through RAG, database retrieval, and function-calling capabilities.

## Architecture Principles
1. **Modularity**: Every component is swappable (models, DB connectors, vector stores, pipelines)
2. **Scalability**: Designed for large datasets with efficient caching and indexing
3. **Extensibility**: Easy to add new agents, connectors, and capabilities
4. **Async-First**: Non-blocking operations for high throughput
5. **Configuration-Driven**: YAML-based module swapping without code changes

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         API Layer                                │
│  (FastAPI / REST endpoints for agent interactions)              │
└────────────────────────────┬────────────────────────────────────┘
                              │
┌─────────────────────────────▼────────────────────────────────────┐
│                      Agent Orchestration Layer                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Metadata     │  │ Pattern      │  │ Tag          │          │
│  │ Agent        │  │ Agent        │  │ Suggestion   │          │
│  │              │  │              │  │ Agent        │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                  │                   │
│  ┌──────▼─────────────────▼──────────────────▼───────┐          │
│  │         Dataset Intelligence Agent (MVP)          │          │
│  │  (Orchestrates multiple agents, function calling) │          │
│  └───────────────────────┬───────────────────────────┘          │
└──────────────────────────┼──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                      Model Layer (Swappable)                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Mistral 7B   │  │ Phi-3        │  │ Qwen 2.5     │          │
│  │ (QLoRA)      │  │ (QLoRA)      │  │ (QLoRA)      │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│         │                 │                  │                   │
│  ┌──────▼─────────────────▼──────────────────▼───────┐          │
│  │         Model Interface (Abstract Base)            │          │
│  │  (generate, function_call, embed, etc.)            │          │
│  └────────────────────────────────────────────────────┘          │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                      RAG Pipeline Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Embedding    │  │ Vector DB    │  │ Retrieval    │          │
│  │ Engine       │  │ (Chroma/     │  │ Pipeline     │          │
│  │ (Swappable)  │  │ LanceDB/     │  │              │          │
│  │              │  │ Milvus)      │  │              │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                  │                   │
│  ┌──────▼─────────────────▼──────────────────▼───────┐          │
│  │         RAG Manager (Chunking, Indexing)          │          │
│  └────────────────────────────────────────────────────┘          │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                    Data Access Layer (Connectors)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ ClickHouse   │  │ MySQL        │  │ Nextcloud    │          │
│  │ Connector    │  │ Connector    │  │ Connector    │          │
│  │ (Async)      │  │ (Async)      │  │ (Future)     │          │
│  └──────┬───────┘  └──────┬───────┘  └──────────────┘          │
│         │                 │                                      │
│  ┌──────▼─────────────────▼──────────────────────────┐          │
│  │         Connection Pool Manager                    │          │
│  │  (Caching, Connection Reuse, Query Optimization)   │          │
│  └────────────────────────────────────────────────────┘          │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                    Data Sources                                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ ClickHouse   │  │ MySQL        │  │ Nextcloud    │          │
│  │ (View        │  │ (Metadata)   │  │ (Files)      │          │
│  │ Patterns)    │  │              │  │              │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└───────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Agent Layer
- **Dataset Intelligence Agent (MVP)**: Main orchestrator that coordinates metadata retrieval, pattern analysis, and tag suggestions
- **Metadata Agent**: Extracts and summarizes video metadata from MySQL
- **Pattern Agent**: Analyzes view patterns and heatmaps from ClickHouse
- **Tag Suggestion Agent**: Proposes tags based on patterns and metadata
- **Synonym Cluster Agent**: Groups related terms (future)

### 2. Model Layer
- Abstract `ModelInterface` that all models implement
- Support for local models (Mistral 7B, Phi-3, Qwen 2.5)
- QLoRA fine-tuning capability
- Function calling support for tool use
- Embedding generation for RAG

### 3. RAG Pipeline
- Chunking strategy for large datasets
- Embedding generation (model-based or dedicated embedding model)
- Vector database for semantic search
- Retrieval pipeline with relevance ranking
- Batch pre-indexing for performance

### 4. Data Connectors
- **ClickHouse**: Async HTTP/native driver for view patterns, heatmaps
- **MySQL**: Async connector for video metadata
- **Nextcloud**: File retrieval (future)
- **GitHub**: Repository access (future)
- All connectors implement a common interface

### 5. Configuration System
- YAML-based configuration
- Module swapping without code changes
- Environment-specific configs (dev, staging, prod)
- Secret management integration

## Data Flow (MVP - Dataset Intelligence Agent)

```
User Request (video_id or dataset_name)
    │
    ▼
Dataset Intelligence Agent
    │
    ├──► Metadata Agent → MySQL Connector → Video Metadata
    │
    ├──► Pattern Agent → ClickHouse Connector → View Patterns/Heatmaps
    │
    └──► RAG Pipeline → Vector DB → Relevant Context
    │
    ▼
Model (with function calling)
    │
    ├──► Function: get_metadata(video_id)
    ├──► Function: get_view_patterns(video_id, time_range)
    ├──► Function: search_similar_videos(query)
    └──► Function: suggest_tags(metadata, patterns)
    │
    ▼
Response:
    - Summary of patterns
    - Notable correlations
    - Anomalies
    - Suggested tags
    - Explanation
    - Next steps for analysts
```

## Scalability Considerations

1. **Caching Layer**: Redis/Memcached for frequently accessed metadata
2. **Indexing Strategy**: Pre-index large tables into vector DB in batches
3. **Connection Pooling**: Efficient DB connection management
4. **Async Processing**: Non-blocking I/O for all external calls
5. **Chunking**: Process large datasets in chunks, not all at once
6. **Lazy Loading**: Load data only when needed

## Future Extensions

1. **Vision Processing**: GPU-based video frame analysis
2. **Auto-tagging**: Automated tag generation from content
3. **Insights Dashboard**: Real-time analytics visualization
4. **Dataset Generation**: Synthetic data creation for training
5. **Synonym Clustering**: Automatic term grouping
6. **Developer Tools**: Internal tooling for data scientists

## Technology Stack

- **Language**: Python 3.10+
- **Async Framework**: asyncio, aiohttp
- **API**: FastAPI
- **Models**: Transformers (HuggingFace), Ollama, or custom inference
- **Vector DB**: Chroma (default), LanceDB, or Milvus
- **Embeddings**: Model-based or sentence-transformers
- **ClickHouse**: clickhouse-connect or async-clickhouse
- **MySQL**: aiomysql or asyncpg (if PostgreSQL)
- **Config**: PyYAML, pydantic-settings
- **Fine-tuning**: PEFT (QLoRA), transformers
