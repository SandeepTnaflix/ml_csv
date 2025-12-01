"""
FastAPI server for TNA Intelligence Core.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import uvicorn
import logging

from ..config import get_config
from ..models import create_model
from ..connectors import ClickHouseConnector, MySQLConnector
from ..agents import DatasetIntelligenceAgent
from ..rag import create_embedding_engine, create_vector_store, create_chunking_strategy

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="TNA Intelligence Core API",
    description="Modular AI agent ecosystem for TNAflix",
    version="1.0.0"
)

# Global state
_agents: Dict[str, Any] = {}
_initialized = False


class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., description="User query or question")
    agent: str = Field(default="dataset_intelligence", description="Agent to use")
    context: Optional[Dict[str, Any]] = Field(None, description="Optional context")


class QueryResponse(BaseModel):
    """Query response model."""
    content: str
    metadata: Dict[str, Any]
    function_calls: Optional[List[Dict[str, Any]]] = None
    reasoning_steps: Optional[List[str]] = None


async def initialize_system():
    """Initialize system components."""
    global _agents, _initialized
    
    if _initialized:
        return
    
    logger.info("Initializing TNA Intelligence Core system...")
    config = get_config()
    
    try:
        # Initialize model
        logger.info(f"Loading model: {config.model.provider}")
        model = create_model(config.model.dict())
        await model.load()
        
        # Initialize connectors
        connectors = {}
        
        if config.connectors.mysql.enabled:
            logger.info("Connecting to MySQL...")
            mysql_conn = MySQLConnector(config.connectors.mysql.dict())
            await mysql_conn.connect()
            connectors["mysql"] = mysql_conn
        
        if config.connectors.clickhouse.enabled:
            logger.info("Connecting to ClickHouse...")
            ch_conn = ClickHouseConnector(config.connectors.clickhouse.dict())
            await ch_conn.connect()
            connectors["clickhouse"] = ch_conn
        
        # Initialize agents
        if config.agents.dataset_intelligence.enabled:
            logger.info("Initializing Dataset Intelligence Agent...")
            agent_config = config.agents.dataset_intelligence.dict()
            _agents["dataset_intelligence"] = DatasetIntelligenceAgent(
                model=model,
                connectors=connectors,
                config=agent_config
            )
        
        _initialized = True
        logger.info("System initialization complete")
    
    except Exception as e:
        logger.error(f"System initialization failed: {str(e)}")
        raise


@app.on_event("startup")
async def startup_event():
    """Initialize system on startup."""
    await initialize_system()


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global _agents
    for agent in _agents.values():
        if hasattr(agent, "model"):
            await agent.model.unload()
        for connector in agent.connectors.values():
            await connector.disconnect()


# CORS middleware
config = get_config()
if config.api.enable_cors:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "TNA Intelligence Core API",
        "version": "1.0.0",
        "status": "running",
        "agents": list(_agents.keys())
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "initialized": _initialized,
        "agents_loaded": len(_agents)
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Process a query using the specified agent.
    
    Args:
        request: Query request with query text and agent name
        
    Returns:
        Agent response with analysis results
    """
    if not _initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    agent_name = request.agent
    if agent_name not in _agents:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not found. Available: {list(_agents.keys())}"
        )
    
    try:
        agent = _agents[agent_name]
        response = await agent.process(
            query=request.query,
            context=request.context
        )
        
        return QueryResponse(
            content=response.content,
            metadata=response.metadata,
            function_calls=response.function_calls,
            reasoning_steps=response.reasoning_steps
        )
    
    except Exception as e:
        logger.error(f"Query processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/agents")
async def list_agents():
    """List available agents."""
    return {
        "agents": list(_agents.keys()),
        "count": len(_agents)
    }


def run_server(host: str = "0.0.0.0", port: int = 8000, workers: int = 1):
    """
    Run the API server.
    
    Args:
        host: Host to bind to
        port: Port to bind to
        workers: Number of worker processes
    """
    uvicorn.run(
        "tna_intelligence_core.api.server:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info"
    )


if __name__ == "__main__":
    config = get_config()
    run_server(
        host=config.api.host,
        port=config.api.port,
        workers=config.api.workers
    )
