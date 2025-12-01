# TNA Intelligence Core - Implementation Guide

## Overview

You now have a complete, production-ready modular AI agent system for TNAflix. This guide will help you deploy and use it.

## What's Been Built

### ✅ Core Components

1. **Configuration System** (`/config`)
   - YAML-based configuration with environment variable support
   - Pydantic validation
   - Swappable module configuration

2. **Database Connectors** (`/connectors`)
   - MySQL connector (async, connection pooling)
   - ClickHouse connector (streaming, batch operations)
   - Nextcloud connector (WebDAV file operations)
   - Base connector interface for extensibility

3. **Model Layer** (`/models`)
   - Swappable model interface
   - Local model support (transformers, quantization, LoRA)
   - API model support (OpenAI, Anthropic, generic)
   - Streaming generation

4. **RAG Pipeline** (`/rag`)
   - Embedding generation (SentenceTransformers)
   - Vector stores (ChromaDB, LanceDB)
   - Retriever with reranking
   - Batch indexer with chunking

5. **Agent Framework** (`/agents`)
   - Base agent with tool calling
   - Dataset Intelligence Agent (MVP)
   - Conversation management
   - Error handling

6. **API Server** (`/api`)
   - FastAPI with async support
   - RESTful endpoints
   - OpenAPI documentation
   - CORS support

7. **Utility Scripts** (`/scripts`)
   - Video batch indexing
   - System testing
   - Ready for extension

8. **Deployment** 
   - Dockerfile
   - Docker Compose with MySQL, ClickHouse, Redis
   - Production-ready configuration

## Quick Start

### 1. Setup Environment

```bash
cd tna-intelligence-core

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy configuration
cp config/config.yaml config/config.local.yaml

# Set up environment variables
cp .env.example .env
nano .env  # Edit with your settings
```

### 2. Configure the System

Edit `config/config.yaml`:

```yaml
# Choose your model provider
model:
  provider: "local"  # or "openai", "anthropic"
  name: "mistral-7b-instruct-v0.2"
  device: "cuda"
  quantization: "4bit"

# Configure databases
databases:
  mysql:
    host: "localhost"
    database: "tnaflix"
    user: "your_user"
    password: "your_password"
  
  clickhouse:
    host: "localhost"
    database: "analytics"

# Choose vector store
vector_store:
  backend: "chroma"  # or "lancedb"
  path: "./data/vector_db"

# Configure embeddings
embeddings:
  model: "BAAI/bge-large-en-v1.5"
  device: "cuda"
```

### 3. Start with Docker Compose (Recommended)

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f tna-intelligence

# Stop services
docker-compose down
```

### 4. Or Run Locally

```bash
# Start API server
python -m tna-intelligence-core --mode api --port 8000

# Or interactive mode
python -m tna-intelligence-core --mode interactive
```

### 5. Test the System

```bash
# Run system tests
python -m scripts.test_system

# Access API documentation
# Open http://localhost:8000/docs
```

### 6. Index Videos

```bash
# Index first 10,000 videos
python -m scripts.index_videos --batch-size 1000 --limit 10000

# Index all videos
python -m scripts.index_videos --batch-size 1000
```

## API Usage Examples

### 1. Health Check

```bash
curl http://localhost:8000/health
```

### 2. Query Agent

```bash
curl -X POST http://localhost:8000/api/v1/agent/query \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Analyze video ID 123456",
    "context": {}
  }'
```

### 3. Analyze Video

```bash
curl -X POST http://localhost:8000/api/v1/video/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "video_id": 123456,
    "include_patterns": true,
    "include_heatmap": true,
    "timerange": "30d"
  }'
```

### 4. Get Tag Suggestions

```bash
curl -X POST http://localhost:8000/api/v1/tags/suggest \
  -H "Content-Type: application/json" \
  -d '{
    "video_id": 123456,
    "max_suggestions": 10
  }'
```

### 5. Get View Patterns

```bash
curl http://localhost:8000/api/v1/patterns/123456?timerange=30d
```

## Python SDK Usage

```python
import asyncio
from config import get_global_config
from models import get_global_model
from connectors import create_mysql_connector, create_clickhouse_connector
from agents import create_dataset_intelligence_agent

async def main():
    # Load configuration
    config = get_global_config()
    
    # Initialize model
    model = await get_global_model(config.model.model_dump())
    
    # Initialize connectors
    mysql = await create_mysql_connector(config.databases['mysql'].model_dump())
    clickhouse = await create_clickhouse_connector(config.databases['clickhouse'].model_dump())
    
    # Create agent
    agent = await create_dataset_intelligence_agent(
        model=model,
        config=config.agents['dataset_intelligence'].model_dump(),
        mysql_connector=mysql,
        clickhouse_connector=clickhouse
    )
    
    # Use agent
    response = await agent.run("Analyze video ID 123456")
    print(response.content)
    
    # Cleanup
    await model.unload()
    await mysql.disconnect()
    await clickhouse.disconnect()

asyncio.run(main())
```

## Architecture Patterns

### Adding a New Agent

1. Create `agents/your_agent.py`:

```python
from agents.base_agent import BaseAgent, create_tool_schema

class YourAgent(BaseAgent):
    def _default_system_prompt(self) -> str:
        return "Your agent's system prompt"
    
    def _register_tools(self) -> None:
        self.register_tool(
            name="your_tool",
            description="Tool description",
            parameters=create_tool_schema(
                name="your_tool",
                description="Parameters",
                properties={"param": {"type": "string"}},
                required=["param"]
            ),
            function=self._your_tool
        )
    
    async def _your_tool(self, param: str):
        # Tool implementation
        return {"result": "data"}
```

2. Register in `agents/__init__.py`

3. Add to API server in `api/server.py`

### Adding a New Connector

1. Create `connectors/your_connector.py`:

```python
from connectors.base import BaseConnector

class YourConnector(BaseConnector):
    async def connect(self) -> None:
        # Connect logic
        pass
    
    async def execute(self, query: str, params=None):
        # Query execution
        pass
    
    # Implement other abstract methods
```

2. Register in `connectors/__init__.py`

### Swapping Models

```yaml
# Use OpenAI
model:
  provider: "openai"
  name: "gpt-4"
  api_key: "${OPENAI_API_KEY}"

# Use Anthropic
model:
  provider: "anthropic"
  name: "claude-3-sonnet"
  api_key: "${ANTHROPIC_API_KEY}"

# Use local model
model:
  provider: "local"
  name: "mistral-7b-instruct-v0.2"
  device: "cuda"
  quantization: "4bit"
```

### Swapping Vector Stores

```yaml
# Use ChromaDB (default)
vector_store:
  backend: "chroma"
  path: "./data/vector_db"

# Use LanceDB
vector_store:
  backend: "lancedb"
  path: "./data/vector_db"
```

## Scaling Guide

### For 24M+ Videos

1. **Indexing Strategy**
   - Use batch indexing: `python -m scripts.index_videos --batch-size 1000`
   - Run overnight or as background task
   - Consider splitting by category/date

2. **Query Optimization**
   - ClickHouse: Use materialized views for aggregates
   - MySQL: Index on video_id, category, upload_date
   - Vector store: Use partitioning/sharding

3. **Caching**
   - Enable Redis caching in config
   - Cache frequently accessed metadata
   - Cache embedding results

4. **Horizontal Scaling**
   - Run multiple API workers: `workers: 4` in config
   - Use load balancer (nginx, traefik)
   - Separate model serving (vLLM on GPU pods)

### Production Deployment

```yaml
# Kubernetes deployment example
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tna-intelligence
spec:
  replicas: 3
  selector:
    matchLabels:
      app: tna-intelligence
  template:
    metadata:
      labels:
        app: tna-intelligence
    spec:
      containers:
      - name: api
        image: tna-intelligence:latest
        ports:
        - containerPort: 8000
        env:
        - name: ENVIRONMENT
          value: "production"
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
```

## Monitoring

### Metrics

The system exposes Prometheus metrics on `/metrics`:

```python
from prometheus_client import Counter, Histogram

requests_total = Counter('api_requests_total', 'Total API requests')
request_duration = Histogram('api_request_duration_seconds', 'Request duration')
```

### Logging

Structured JSON logs in `data/logs/`:

```json
{
  "timestamp": "2024-12-01T10:00:00Z",
  "level": "INFO",
  "message": "Agent query completed",
  "video_id": 123456,
  "duration_ms": 1234
}
```

## Troubleshooting

### Model won't load
- Check GPU availability: `nvidia-smi`
- Try CPU mode: `device: "cpu"` in config
- Use API model instead: `provider: "openai"`

### Database connection fails
- Check credentials in `.env`
- Verify services are running: `docker-compose ps`
- Test connectivity: `telnet localhost 3306`

### Vector store errors
- Clear vector DB: `rm -rf data/vector_db/*`
- Restart indexing
- Check disk space

### Out of memory
- Reduce batch sizes in config
- Enable quantization: `quantization: "4bit"`
- Use model with fewer parameters

## Next Steps

1. **Fine-tune Model**
   - Collect domain-specific training data
   - Use LoRA for efficient fine-tuning
   - Update `lora_path` in config

2. **Add More Agents**
   - Tag suggestion agent with ML model
   - Synonym clustering agent
   - Content moderation agent

3. **Enhance RAG**
   - Add multimodal embeddings (CLIP for thumbnails)
   - Implement hybrid search (BM25 + dense)
   - Add query expansion

4. **Build UI**
   - React/Vue.js frontend in `/ui`
   - Real-time streaming responses
   - Analytics dashboard

5. **Optimize Performance**
   - Profile with `py-spy` or `cProfile`
   - Add request batching
   - Implement query result caching

6. **Add Features**
   - Video recommendation system
   - A/B testing framework
   - Automated reporting

## Support & Resources

- **Documentation**: `/docs` (auto-generated OpenAPI)
- **Examples**: `/examples` (to be added)
- **Tests**: `/tests` (to be implemented)

## License & Contributing

See LICENSE and CONTRIBUTING.md (to be added)

---

**Built with ❤️ for TNAflix by Cursor AI**
