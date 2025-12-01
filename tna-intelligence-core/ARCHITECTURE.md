# TNA Intelligence Core - System Architecture

## Overview

TNA Intelligence Core is a modular, domain-specialized agent ecosystem designed for large-scale data analysis on TNAflix datasets. The system is built with modularity, scalability, and extensibility as core principles.

## Architecture Layers

### 1. API Layer
- **Purpose**: RESTful API interface for agent orchestration
- **Technology**: FastAPI
- **Features**:
  - Async request handling
  - CORS support
  - Health checks
  - Agent routing

### 2. Agent Orchestration Layer
- **Purpose**: Coordinate multiple specialized agents
- **Agents**:
  - Dataset Intelligence Agent (MVP)
  - Metadata Agent (future)
  - Pattern Agent (future)
  - Tag Suggestion Agent (future)
- **Features**:
  - Function calling
  - Multi-step reasoning
  - Context management

### 3. Model Layer
- **Purpose**: Abstract LLM interface for swappable models
- **Supported Models**:
  - Mistral 7B (implemented)
  - Phi-3 (stub)
  - Qwen 2.5 (stub)
- **Features**:
  - QLoRA fine-tuning support
  - Function calling
  - Streaming generation
  - Token counting

### 4. RAG Pipeline Layer
- **Components**:
  - Embedding Engine (sentence-transformers)
  - Vector Store (Chroma/LanceDB/Milvus)
  - Chunking Strategies
- **Purpose**: Pre-indexed semantic search for efficient retrieval
- **Features**:
  - Batch indexing
  - Similarity search
  - Metadata filtering

### 5. Data Connector Layer
- **Connectors**:
  - ClickHouse (view patterns, heatmaps)
  - MySQL (video metadata)
  - Nextcloud (files, stub)
  - GitHub (repositories, stub)
- **Features**:
  - Async operations
  - Connection pooling
  - Streaming queries
  - Error handling

## Data Flow

```
User Query
    ↓
API Server
    ↓
Agent Selection
    ↓
Function Calling (if needed)
    ↓
Data Connectors (MySQL/ClickHouse)
    ↓
RAG Retrieval (optional)
    ↓
LLM Generation
    ↓
Response Formatting
    ↓
User Response
```

## Key Design Patterns

### 1. Factory Pattern
- Model creation: `create_model(config)`
- Connector creation: Direct instantiation with config
- Embedding/Vector Store: Factory functions

### 2. Strategy Pattern
- Chunking strategies (fixed-size, sentence-aware)
- Embedding providers (sentence-transformers, OpenAI, etc.)
- Vector store providers (Chroma, LanceDB, Milvus)

### 3. Dependency Injection
- Agents receive model and connectors via constructor
- Configuration-driven initialization
- Easy testing and mocking

## Scalability Considerations

### 1. Pre-indexing
- Batch indexing pipeline for 24M+ videos
- Checkpointing for resumability
- Parallel processing

### 2. Caching
- Vector store caching
- Query result caching (future)
- Embedding caching (future)

### 3. Async Operations
- All I/O operations are async
- Connection pooling
- Streaming for large datasets

### 4. Resource Management
- Model loading/unloading
- Connection lifecycle management
- Memory-efficient batch processing

## Configuration System

- YAML-based configuration
- Pydantic schema validation
- Runtime configuration reloading
- Environment variable support (future)

## Extension Points

### Adding a New Model
1. Create model class inheriting from `BaseModel`
2. Implement required methods
3. Add to factory function
4. Update config schema

### Adding a New Connector
1. Create connector class inheriting from `BaseConnector`
2. Implement async methods
3. Add connector initialization in API server

### Adding a New Agent
1. Create agent class inheriting from `BaseAgent`
2. Implement `process()` method
3. Define functions (if using function calling)
4. Register in API server

### Adding a New Vector Store
1. Create vector store class inheriting from `BaseVectorStore`
2. Implement CRUD operations
3. Add to factory function

## Performance Targets

- Query latency: < 5 seconds (with caching)
- Indexing throughput: 1000+ videos/minute
- Concurrent requests: 100+
- Vector search latency: < 100ms

## Security Considerations

- Parameterized queries (SQL injection prevention)
- Connection credentials in config (not hardcoded)
- API rate limiting
- Input validation via Pydantic

## Future Enhancements

1. **Vision Processing**: GPU-based video analysis
2. **Auto-tagging**: ML-based tag generation
3. **Synonym Clustering**: Semantic tag grouping
4. **Insights Generation**: Automated report generation
5. **Developer Tools**: Internal tooling for analysts
