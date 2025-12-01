# Quick Start Guide

## Installation

1. **Clone the repository**
   ```bash
   cd /workspace/tna-intelligence-core
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   Or install as a package:
   ```bash
   pip install -e .
   ```

## Configuration

1. **Edit configuration file**
   ```bash
   nano config/default.yaml
   ```

2. **Update database connections**
   - Set MySQL host, port, database, user, password
   - Set ClickHouse host, port, database, user, password

3. **Configure model**
   - Choose model provider (mistral, phi3, qwen)
   - Set model name/path
   - Configure device (cuda/cpu)

## Running the System

### 1. Pre-index Data (Optional but Recommended)

Index video metadata into vector store for faster RAG:

```bash
python scripts/index_data.py
```

This will:
- Connect to MySQL
- Fetch video metadata
- Generate embeddings
- Store in vector database

### 2. Start API Server

```bash
python -m api.server
```

Or use the entry point:
```bash
tna-intelligence-api
```

The API will be available at `http://localhost:8000`

### 3. Query the API

**Using curl:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Analyze video 12345 and provide insights",
    "agent": "dataset_intelligence"
  }'
```

**Using Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={
        "query": "What are the viewing patterns for video 12345?",
        "agent": "dataset_intelligence"
    }
)

print(response.json())
```

## Example Queries

1. **Analyze a specific video:**
   ```json
   {
     "query": "Analyze video 12345",
     "agent": "dataset_intelligence"
   }
   ```

2. **Get view patterns:**
   ```json
   {
     "query": "Show me view patterns for video 12345 from 2024-01-01 to 2024-01-31",
     "agent": "dataset_intelligence"
   }
   ```

3. **Get insights:**
   ```json
   {
     "query": "What are the correlations between video metadata and view counts?",
     "agent": "dataset_intelligence"
   }
   ```

## API Endpoints

- `GET /` - Root endpoint with service info
- `GET /health` - Health check
- `GET /agents` - List available agents
- `POST /query` - Process a query

## Troubleshooting

### Connection Errors

If you see connection errors:
1. Check database credentials in `config/default.yaml`
2. Ensure databases are running and accessible
3. Check firewall/network settings

### Model Loading Errors

If model fails to load:
1. Ensure you have enough GPU memory (or use CPU)
2. Check model path/name in config
3. Verify transformers library is installed
4. For QLoRA, ensure bitsandbytes is installed

### Import Errors

If you see import errors:
1. Ensure you're in the correct directory
2. Activate virtual environment
3. Install dependencies: `pip install -r requirements.txt`

## Next Steps

1. **Fine-tune models**: See `scripts/fine_tune.py` (TODO)
2. **Add custom agents**: Extend `BaseAgent` class
3. **Configure RAG**: Adjust chunking and retrieval parameters
4. **Scale deployment**: Use multiple workers, load balancer

## Support

For issues or questions, refer to:
- `ARCHITECTURE.md` - System architecture details
- `IMPLEMENTATION_PLAN.md` - Development roadmap
- `README.md` - Overview and design principles
