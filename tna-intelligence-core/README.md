# TNA Intelligence Core

A modular, domain-specialized AI agent ecosystem for TNAflix data intelligence, analytics, and automation.

## Features

- 🎯 **Modular Architecture**: Every component is swappable via configuration
- 🚀 **Scalable**: Designed for 24M+ videos, billions of analytics rows
- ⚡ **Async-First**: All I/O operations are asynchronous
- 🔧 **Production-Ready**: Clean, typed, tested, documented code
- 🤖 **Multi-Agent**: Specialized agents for different tasks
- 📊 **RAG-Enabled**: Vector search over massive datasets
- 🔌 **Multi-Database**: ClickHouse, MySQL, Vector stores

## Quick Start

### Installation

```bash
# Clone repository
git clone <repo-url>
cd tna-intelligence-core

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Copy config template
cp config/config.example.yaml config/config.yaml

# Edit configuration
nano config/config.yaml
```

### Configuration

Edit `config/config.yaml` to set up:
- Database connections (MySQL, ClickHouse)
- Model settings (local or API)
- Vector store backend
- Agent configurations

### Run the API Server

```bash
python -m api.server
```

API will be available at `http://localhost:8000`

Documentation: `http://localhost:8000/docs`

### Example Usage

```python
from agents.dataset_intelligence import DatasetIntelligenceAgent
from config.config_loader import load_config

# Initialize
config = load_config()
agent = DatasetIntelligenceAgent(config)

# Analyze a video
result = await agent.analyze_video(video_id=123456)

print(result.summary)
print(result.suggested_tags)
print(result.anomalies)
```

## Project Structure

```
tna-intelligence-core/
├── agents/              # AI agents (modular, specialized)
├── models/              # Model layer (swappable LLMs)
├── connectors/          # Database connectors (ClickHouse, MySQL, etc.)
├── rag/                 # RAG pipeline (embeddings, vector store)
├── pipelines/           # Batch processing pipelines
├── api/                 # FastAPI server
├── config/              # Configuration files
├── scripts/             # Utility scripts
├── tests/               # Unit and integration tests
├── data/                # Data storage (vector DB, cache, logs)
└── ui/                  # Optional UI components
```

## Architecture

See [ARCHITECTURE.md](../ARCHITECTURE.md) for detailed system design.

## Agents

### Dataset Intelligence Agent (MVP)
Analyzes videos and datasets, provides insights, suggests tags.

**Input**: `video_id` or dataset name

**Output**:
- Summary of patterns
- Notable correlations
- Anomalies
- Suggested tags
- Recommendations

### Other Agents
- **Metadata Agent**: Video metadata operations
- **Pattern Analysis Agent**: View patterns, heatmaps
- **Tag Suggestion Agent**: Context-aware tagging
- **Synonym Cluster Agent**: Tag deduplication

## Development

### Running Tests

```bash
pytest tests/
```

### Code Quality

```bash
# Type checking
mypy .

# Linting
ruff check .

# Formatting
black .
```

### Building Docker Image

```bash
docker build -t tna-intelligence-core .
docker run -p 8000:8000 tna-intelligence-core
```

## API Endpoints

- `POST /api/v1/agent/query` - Query any agent
- `POST /api/v1/dataset/analyze` - Analyze dataset
- `GET /api/v1/video/{id}/insights` - Get video insights
- `POST /api/v1/tags/suggest` - Tag suggestions
- `GET /api/v1/patterns/{video_id}` - View patterns
- `WS /api/v1/stream` - Streaming responses

See full API docs at `/docs` when server is running.

## Configuration

All modules are configurable via `config/config.yaml`:

- **Model**: Switch between Mistral, Phi-3, Qwen, or any compatible model
- **Vector Store**: Chroma, LanceDB, or Milvus
- **Embeddings**: Any sentence-transformers model
- **Databases**: Connection strings and pool sizes
- **Agents**: Enable/disable, configure parameters

## Scaling

Designed for massive datasets:
- **Videos**: 24M+ (batch indexing, incremental updates)
- **Analytics**: Billions of rows (aggregated queries, materialized views)
- **Latency**: < 2s for RAG queries with caching

## License

[Add your license here]

## Contributing

[Add contributing guidelines here]

## Support

[Add support information here]
