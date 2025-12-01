# TNA Intelligence Core

> A modular, domain-specialized agent ecosystem for TNAflix analytics and intelligence.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              TNA INTELLIGENCE CORE                               │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐       │
│  │  API Layer  │    │  UI Layer   │    │   CLI/SDK   │    │  Webhooks   │       │
│  │  (FastAPI)  │    │  (Optional) │    │             │    │             │       │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘    └──────┬──────┘       │
│         │                  │                  │                  │              │
│         └──────────────────┴──────────────────┴──────────────────┘              │
│                                      │                                           │
│  ┌───────────────────────────────────┴───────────────────────────────────┐      │
│  │                         AGENT ORCHESTRATOR                             │      │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐      │      │
│  │  │  Metadata   │ │   Pattern   │ │    Tag      │ │   Synonym   │      │      │
│  │  │   Agent     │ │   Agent     │ │   Agent     │ │   Cluster   │      │      │
│  │  └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘      │      │
│  │         └────────────────┴────────────────┴──────────────┘            │      │
│  └───────────────────────────────────┬───────────────────────────────────┘      │
│                                      │                                           │
│  ┌───────────────────────────────────┴───────────────────────────────────┐      │
│  │                           PIPELINE LAYER                               │      │
│  │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐     │      │
│  │  │   RAG Pipeline   │  │  Index Pipeline  │  │  Batch Pipeline  │     │      │
│  │  │  (Query + Gen)   │  │  (Embed + Store) │  │  (Async Ingest)  │     │      │
│  │  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘     │      │
│  └───────────┴──────────────────────┴──────────────────────┴─────────────┘      │
│                                      │                                           │
│  ┌───────────────────────────────────┴───────────────────────────────────┐      │
│  │                           MODEL LAYER                                  │      │
│  │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐     │      │
│  │  │    LLM Engine    │  │ Embedding Engine │  │  Fine-Tune Layer │     │      │
│  │  │ Mistral/Phi/Qwen │  │ (Sentence-Trans) │  │   (QLoRA/LoRA)   │     │      │
│  │  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘     │      │
│  └───────────┴──────────────────────┴──────────────────────┴─────────────┘      │
│                                      │                                           │
│  ┌───────────────────────────────────┴───────────────────────────────────┐      │
│  │                         DATA ACCESS LAYER                              │      │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐      │      │
│  │  │ClickHse │  │  MySQL  │  │Nextcloud│  │ GitHub  │  │ Vector  │      │      │
│  │  │Connector│  │Connector│  │Connector│  │Connector│  │   DB    │      │      │
│  │  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘      │      │
│  └───────┴────────────┴────────────┴────────────┴────────────┴───────────┘      │
│                                      │                                           │
│  ┌───────────────────────────────────┴───────────────────────────────────┐      │
│  │                         CACHING & INDEX LAYER                          │      │
│  │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐     │      │
│  │  │   Redis Cache    │  │  Pre-computed    │  │   Materialized   │     │      │
│  │  │   (Hot Data)     │  │    Embeddings    │  │      Views       │     │      │
│  │  └──────────────────┘  └──────────────────┘  └──────────────────┘     │      │
│  └───────────────────────────────────────────────────────────────────────┘      │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘

External Data Sources:
┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│  ClickHouse │  │    MySQL    │  │  Nextcloud  │  │   GitHub    │
│  (24M+ rows)│  │  (Metadata) │  │   (Files)   │  │   (Repos)   │
└─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘
```

## 🎯 Core Principles

1. **Modular & Swappable**: Every component can be replaced without touching other parts
2. **Async-First**: All I/O operations are async for maximum throughput
3. **Scale-Ready**: Designed for 24M+ videos and billions of rows
4. **Config-Driven**: YAML configuration for easy module swapping
5. **Type-Safe**: Full type hints throughout the codebase

## 📁 Project Structure

```
/tna-intelligence-core
├── agents/                 # Domain-specialized agents
│   ├── base.py            # Abstract base agent
│   ├── metadata_agent.py  # Video metadata analysis
│   ├── pattern_agent.py   # View pattern analysis
│   ├── tag_agent.py       # Tag suggestion agent
│   └── synonym_agent.py   # Synonym clustering
│
├── models/                 # LLM & embedding models
│   ├── base.py            # Abstract model interfaces
│   ├── llm/               # LLM implementations
│   └── embeddings/        # Embedding implementations
│
├── pipelines/              # Processing pipelines
│   ├── rag.py             # RAG pipeline
│   ├── indexing.py        # Batch indexing
│   └── ingestion.py       # Data ingestion
│
├── connectors/             # Data source connectors
│   ├── base.py            # Abstract connector
│   ├── clickhouse.py      # ClickHouse connector
│   ├── mysql.py           # MySQL connector
│   ├── nextcloud.py       # Nextcloud connector
│   └── github.py          # GitHub connector
│
├── rag/                    # RAG components
│   ├── vectorstore/       # Vector DB implementations
│   ├── retriever.py       # Document retrieval
│   └── generator.py       # Response generation
│
├── core/                   # Core infrastructure
│   ├── config.py          # Configuration management
│   ├── registry.py        # Component registry
│   └── orchestrator.py    # Agent orchestration
│
├── api/                    # API layer
│   ├── main.py            # FastAPI application
│   ├── routes/            # API routes
│   └── schemas/           # Pydantic schemas
│
├── utils/                  # Utilities
│   ├── logging.py         # Logging setup
│   ├── cache.py           # Caching utilities
│   └── async_utils.py     # Async helpers
│
├── config/                 # Configuration files
│   ├── default.yaml       # Default configuration
│   └── agents.yaml        # Agent configurations
│
├── scripts/                # Utility scripts
│   ├── index_data.py      # Data indexing script
│   └── setup_vectordb.py  # Vector DB setup
│
└── tests/                  # Test suite
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Configure
cp config/default.yaml config/local.yaml
# Edit config/local.yaml with your settings

# Run the API server
python -m api.main

# Or use the CLI
python -m scripts.query "Analyze video patterns for video_id=12345"
```

## 🔧 Configuration

All modules are configured via YAML:

```yaml
model:
  provider: "mistral"  # or "phi", "qwen", "openai"
  model_name: "mistral-7b-instruct"
  
vector_store:
  provider: "chroma"  # or "lancedb", "milvus"
  
connectors:
  clickhouse:
    host: "localhost"
    port: 8123
  mysql:
    host: "localhost"
    port: 3306
```

## 📊 MVP: Dataset Intelligence Agent

The first agent provides:
- Pattern summaries from view data
- Correlation detection
- Anomaly identification
- Tag suggestions
- Analyst-ready insights

## 🛠️ Tech Stack

- **LLMs**: Mistral 7B, Phi-3, Qwen 2.5 (QLoRA-tunable)
- **Embeddings**: Sentence-Transformers, OpenAI
- **Vector DB**: ChromaDB, LanceDB, Milvus
- **Databases**: ClickHouse, MySQL
- **API**: FastAPI, async/await
- **Caching**: Redis (optional)

## License

Internal use only - TNAflix
