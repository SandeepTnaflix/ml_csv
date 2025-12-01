# TNA Intelligence Core

A modular, domain-specialized agent ecosystem for TNAflix that enables intelligent analysis of large-scale datasets through RAG, database retrieval, and function-calling capabilities.

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure your environment:
```bash
cp config/config.example.yaml config/config.yaml
# Edit config.yaml with your database credentials
```

3. Run the API server:
```bash
python -m api.server
```

4. Test the Dataset Intelligence Agent:
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"video_id": "12345"}'
```

## Project Structure

```
tna-intelligence-core/
├── agents/              # Agent implementations
├── models/              # Model interfaces and implementations
├── pipelines/           # Data processing pipelines
├── connectors/          # Database and external service connectors
├── rag/                 # RAG pipeline components
├── scripts/             # Utility scripts (indexing, fine-tuning)
├── api/                 # FastAPI server
├── ui/                  # Optional UI components
├── config/              # Configuration files
└── tests/               # Test suite
```

## Architecture

See [ARCHITECTURE.md](./ARCHITECTURE.md) for detailed system architecture.

## Configuration

The system uses YAML-based configuration for easy module swapping. See `config/config.example.yaml` for details.

## Development

See [DEVELOPMENT.md](./DEVELOPMENT.md) for development guidelines and contribution instructions.
