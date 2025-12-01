# TNA Intelligence Core

A modular, domain-specialized agent ecosystem for TNAflix, designed for large-scale data analysis, auto-tagging, insights generation, and intelligent dataset operations.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         API Layer                                │
│  (FastAPI / REST endpoints for agent orchestration)              │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    Agent Orchestration Layer                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Metadata     │  │ Pattern      │  │ Tag          │          │
│  │ Agent        │  │ Agent        │  │ Suggestion   │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│  ┌──────▼─────────────────▼─────────────────▼───────┐          │
│  │         Dataset Intelligence Agent (MVP)          │          │
│  │  (Function-calling, multi-source reasoning)       │          │
│  └───────────────────────┬───────────────────────────┘          │
└───────────────────────────┼─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                      Model Layer (Swappable)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Mistral 7B   │  │ Phi-3        │  │ Qwen 2.5     │          │
│  │ (QLoRA)      │  │ (QLoRA)      │  │ (QLoRA)      │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         └─────────────────┼─────────────────┘                   │
│                    BaseModelInterface                           │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    RAG Pipeline Layer                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Embedding    │  │ Vector DB    │  │ Chunking     │          │
│  │ Engine       │  │ (Chroma/     │  │ Strategy     │          │
│  │ (Swappable)  │  │ LanceDB/     │  │              │          │
│  │              │  │ Milvus)      │  │              │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         └─────────────────┼─────────────────┘                   │
│              Pre-indexed Cache Layer (24M+ videos)               │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    Data Connector Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ ClickHouse   │  │ MySQL        │  │ Nextcloud    │          │
│  │ Connector    │  │ Connector    │  │ Connector    │          │
│  │ (Async)      │  │ (Async)      │  │ (Async)      │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│  ┌──────▼─────────────────▼─────────────────▼───────┐          │
│  │         BaseConnectorInterface                    │          │
│  └───────────────────────────────────────────────────┘          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                      Data Sources                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ ClickHouse   │  │ MySQL        │  │ Nextcloud/   │          │
│  │ (View        │  │ (Metadata)   │  │ GitHub       │          │
│  │ Patterns)    │  │              │  │ (Files)      │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

## Key Design Principles

1. **Modularity**: Every component is swappable via configuration
2. **Scalability**: Designed for 24M+ videos, billions of view rows
3. **Efficiency**: Pre-indexing, caching, async operations
4. **Extensibility**: Easy to add new agents, models, connectors
5. **Production-Ready**: Clean code, proper error handling, logging

## Project Structure

```
tna-intelligence-core/
├── agents/              # Agent implementations
│   ├── base.py         # Base agent interface
│   ├── dataset_intelligence.py  # MVP agent
│   ├── metadata_agent.py
│   ├── pattern_agent.py
│   └── tag_suggestion_agent.py
├── models/             # Model abstractions
│   ├── base.py        # Base model interface
│   ├── mistral.py     # Mistral 7B implementation
│   ├── phi3.py        # Phi-3 implementation
│   └── qwen.py        # Qwen 2.5 implementation
├── pipelines/          # Processing pipelines
│   ├── indexing.py    # Batch indexing pipeline
│   └── rag.py         # RAG pipeline orchestration
├── connectors/         # Data source connectors
│   ├── base.py        # Base connector interface
│   ├── clickhouse.py  # ClickHouse connector
│   ├── mysql.py       # MySQL connector
│   ├── nextcloud.py   # Nextcloud connector
│   └── github.py      # GitHub connector
├── rag/               # RAG components
│   ├── embedding.py   # Embedding engine abstraction
│   ├── vector_store.py # Vector DB abstraction
│   └── chunking.py    # Text chunking strategies
├── api/               # API server
│   ├── server.py      # FastAPI application
│   └── routes/        # API routes
├── config/            # Configuration files
│   ├── default.yaml   # Default configuration
│   └── schema.py      # Config validation
├── scripts/           # Utility scripts
│   ├── index_data.py  # Batch indexing script
│   └── fine_tune.py   # QLoRA fine-tuning script
├── tests/             # Test suite
└── requirements.txt   # Python dependencies
```

## MVP: Dataset Intelligence Agent

The MVP agent can:
- Accept `video_id` or dataset name as input
- Query MySQL for video metadata
- Query ClickHouse for view patterns/heatmaps
- Generate summaries, correlations, anomalies
- Suggest tags and next steps for analysts

## Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Configure: Edit `config/default.yaml`
3. Run indexing: `python scripts/index_data.py`
4. Start API: `python -m api.server`

## Configuration

All modules are swappable via `config/default.yaml`:
- Model selection (Mistral/Phi-3/Qwen)
- Vector DB selection (Chroma/LanceDB/Milvus)
- Embedding engine selection
- Connector configurations

## Future Extensions

- Auto-tagging agent
- Synonym clustering agent
- Insights generation agent
- Vision processing (GPU-based)
- Internal developer tools
