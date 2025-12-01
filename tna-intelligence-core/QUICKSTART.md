# TNA Intelligence Core - Quick Start Guide

## Prerequisites

- Python 3.10+
- MySQL database with video metadata
- ClickHouse database with view patterns (optional for MVP)
- Ollama installed (for local models) OR access to HuggingFace models

## Installation

1. **Clone/Navigate to the project:**
```bash
cd tna-intelligence-core
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure the system:**
```bash
cp config/config.example.yaml config/config.yaml
```

Edit `config/config.yaml` with your database credentials and model preferences.

## Configuration

### Basic Configuration

Edit `config/config.yaml`:

```yaml
# Model Configuration
model:
  provider: "ollama"  # or "transformers"
  model_name: "mistral:7b"  # For Ollama

# Database Configuration
databases:
  mysql:
    host: "localhost"
    port: 3306
    database: "tnaflix"
    username: "your_username"
    password: "your_password"
  
  clickhouse:
    host: "localhost"
    port: 8123
    database: "default"
    username: "default"
    password: ""
```

### Using Ollama (Recommended for MVP)

1. Install Ollama: https://ollama.ai
2. Pull a model:
```bash
ollama pull mistral:7b
# or
ollama pull phi3
# or
ollama pull qwen2.5:7b
```

3. Update `config/config.yaml`:
```yaml
model:
  provider: "ollama"
  model_name: "mistral:7b"
```

## Running the API Server

```bash
python -m api.server
```

The API will be available at `http://localhost:8000`

### API Endpoints

- `GET /` - Service info
- `GET /health` - Health check
- `POST /api/v1/analyze` - Analyze video or dataset
- `GET /api/v1/functions` - List available functions

### Example API Request

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "video_id": "12345"
  }'
```

## Using the Agent Programmatically

```python
import asyncio
from agents.dataset_intelligence_agent import DatasetIntelligenceAgent
from models.model_factory import create_model

async def main():
    # Create model
    model = create_model()
    
    # Create agent
    agent = DatasetIntelligenceAgent(model=model)
    
    # Analyze a video
    results = await agent.execute({
        "video_id": "12345"
    })
    
    print("Summary:", results["summary"]["analysis"])
    print("Tags:", results["components"]["tags"])

if __name__ == "__main__":
    asyncio.run(main())
```

## Pre-indexing Database Content

To improve RAG performance, pre-index video metadata:

```bash
# Index first 10,000 videos
python scripts/index_database.py 10000 1000

# Arguments: [limit] [batch_size]
```

## Testing the System

1. **Test database connections:**
```python
from connectors.mysql_connector import MySQLConnector
import asyncio

async def test():
    mysql = MySQLConnector()
    await mysql.connect()
    print("Connected:", mysql.is_connected())
    await mysql.disconnect()

asyncio.run(test())
```

2. **Test model:**
```python
from models.model_factory import create_model
import asyncio

async def test():
    model = create_model()
    response = await model.generate("Hello, how are you?")
    print(response.content)

asyncio.run(test())
```

## Troubleshooting

### Model Not Found (Ollama)
- Ensure Ollama is running: `ollama serve`
- Verify model is pulled: `ollama list`
- Check model name in config matches exactly

### Database Connection Errors
- Verify credentials in `config/config.yaml`
- Check database is running and accessible
- Test connection manually with database client

### Import Errors
- Ensure you're in the project root directory
- Verify virtual environment is activated
- Check all dependencies are installed: `pip install -r requirements.txt`

## Next Steps

1. **Customize prompts**: Edit agent prompts in `agents/` for better results
2. **Add caching**: Implement Redis for frequently accessed data
3. **Fine-tune model**: Use QLoRA to fine-tune on your data
4. **Extend agents**: Add new specialized agents for your use cases

## Architecture Overview

```
User Request
    ↓
API Server (FastAPI)
    ↓
Dataset Intelligence Agent
    ├── Metadata Agent → MySQL
    ├── Pattern Agent → ClickHouse
    └── Tag Agent → Model
    ↓
Model (Ollama/Transformers)
    ↓
Response (Analysis + Tags)
```

For detailed architecture, see [ARCHITECTURE.md](./ARCHITECTURE.md)
