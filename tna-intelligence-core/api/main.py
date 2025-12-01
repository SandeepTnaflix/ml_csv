"""
API Server
==========

FastAPI application for TNA Intelligence Core.

Provides REST endpoints for:
- Agent queries
- Dataset analysis
- Health checks
- Configuration

Usage:
    uvicorn api.main:app --reload
    
    # Or programmatically
    from api.main import create_app
    app = create_app()
"""

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.config import Config, get_config
from core.orchestrator import AgentOrchestrator, OrchestratorResult

logger = logging.getLogger(__name__)


# ============================================================================
# Request/Response Models
# ============================================================================

class QueryRequest(BaseModel):
    """Request for agent query."""
    query: str = Field(..., description="The query to process")
    context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional context (video_id, dataset, etc.)"
    )
    agents: Optional[List[str]] = Field(
        default=None,
        description="Specific agents to use (optional)"
    )


class QueryResponse(BaseModel):
    """Response from agent query."""
    success: bool
    query: str
    response: str
    agents_used: List[str]
    total_time_ms: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentQueryRequest(BaseModel):
    """Request for specific agent."""
    query: str
    context: Optional[Dict[str, Any]] = None


class AgentQueryResponse(BaseModel):
    """Response from specific agent."""
    success: bool
    agent: str
    query: str
    response: str
    steps: List[Dict[str, Any]]
    execution_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    agents: List[str]
    components: Dict[str, str]


class DatasetSummaryRequest(BaseModel):
    """Request for dataset summary."""
    dataset: str
    sample_size: int = 5


class AnalyzeVideoRequest(BaseModel):
    """Request for video analysis."""
    video_id: int
    include_patterns: bool = True
    include_heatmap: bool = True
    include_tags: bool = True


# ============================================================================
# Application State
# ============================================================================

class AppState:
    """Application state container."""
    
    def __init__(self):
        self.config: Optional[Config] = None
        self.orchestrator: Optional[AgentOrchestrator] = None
        self.initialized: bool = False


state = AppState()


# ============================================================================
# Lifespan Management
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup
    logger.info("Starting TNA Intelligence Core API...")
    
    state.config = get_config()
    state.orchestrator = AgentOrchestrator(state.config)
    await state.orchestrator.initialize()
    state.initialized = True
    
    logger.info("API startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down TNA Intelligence Core API...")
    state.initialized = False


# ============================================================================
# Application Factory
# ============================================================================

def create_app(config: Optional[Config] = None) -> FastAPI:
    """
    Create the FastAPI application.
    
    Args:
        config: Optional configuration override
        
    Returns:
        Configured FastAPI application
    """
    if config:
        state.config = config
    
    app = FastAPI(
        title="TNA Intelligence Core",
        description="AI-powered analytics for TNAflix datasets",
        version="0.1.0",
        lifespan=lifespan
    )
    
    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return app


# Create default application
app = create_app()


# ============================================================================
# Dependency Injection
# ============================================================================

async def get_orchestrator() -> AgentOrchestrator:
    """Get the agent orchestrator."""
    if not state.initialized or state.orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Service not ready"
        )
    return state.orchestrator


# ============================================================================
# Routes
# ============================================================================

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with health information."""
    return HealthResponse(
        status="healthy" if state.initialized else "initializing",
        version="0.1.0",
        agents=state.orchestrator.get_available_agents() if state.orchestrator else [],
        components={
            "orchestrator": "ready" if state.initialized else "initializing",
            "config": "loaded" if state.config else "not_loaded"
        }
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return await root()


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator)
):
    """
    Process a query using the agent orchestrator.
    
    The orchestrator will route the query to appropriate agents.
    """
    try:
        result = await orchestrator.run(
            query=request.query,
            context=request.context,
            agents=request.agents
        )
        
        return QueryResponse(
            success=result.success,
            query=request.query,
            response=result.final_response or "",
            agents_used=result.metadata.get("agents_used", []),
            total_time_ms=result.total_time_ms,
            metadata={
                "task_count": len(result.tasks),
                "timestamp": result.metadata.get("timestamp")
            }
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agents/{agent_name}/query", response_model=AgentQueryResponse)
async def query_agent(
    agent_name: str,
    request: AgentQueryRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator)
):
    """
    Query a specific agent directly.
    
    Available agents: dataset_intelligence, metadata, pattern, tag_suggestion
    """
    try:
        result = await orchestrator.run_single_agent(
            agent_name=agent_name,
            query=request.query,
            context=request.context
        )
        
        return AgentQueryResponse(
            success=result.success,
            agent=agent_name,
            query=request.query,
            response=result.result.response if result.result else "",
            steps=[
                {
                    "step": s.step_number,
                    "action": s.action,
                    "tool": s.tool_name
                }
                for s in (result.result.steps if result.result else [])
            ],
            execution_time_ms=result.execution_time_ms
        )
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Agent query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/agents")
async def list_agents(
    orchestrator: AgentOrchestrator = Depends(get_orchestrator)
):
    """List available agents."""
    return {
        "agents": orchestrator.get_available_agents()
    }


@app.post("/analyze/video")
async def analyze_video(
    request: AnalyzeVideoRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator)
):
    """
    Comprehensive video analysis.
    
    Runs multiple agents to analyze metadata, patterns, and tags.
    """
    try:
        # Build query based on options
        query_parts = [f"Analyze video with ID {request.video_id}"]
        if request.include_patterns:
            query_parts.append("including view patterns")
        if request.include_heatmap:
            query_parts.append("and engagement heatmap")
        if request.include_tags:
            query_parts.append("with tag suggestions")
        
        query = " ".join(query_parts)
        
        result = await orchestrator.run(
            query=query,
            context={"video_id": request.video_id}
        )
        
        return {
            "success": result.success,
            "video_id": request.video_id,
            "analysis": result.final_response,
            "agents_used": result.metadata.get("agents_used", []),
            "total_time_ms": result.total_time_ms
        }
        
    except Exception as e:
        logger.error(f"Video analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/dataset")
async def analyze_dataset(
    request: DatasetSummaryRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator)
):
    """
    Get dataset summary and analysis.
    
    Available datasets: videos, view_patterns, heatmaps, tags
    """
    try:
        result = await orchestrator.run(
            query=f"Get summary and analysis of the {request.dataset} dataset with {request.sample_size} sample rows",
            context={"dataset": request.dataset, "sample_size": request.sample_size}
        )
        
        return {
            "success": result.success,
            "dataset": request.dataset,
            "analysis": result.final_response,
            "total_time_ms": result.total_time_ms
        }
        
    except Exception as e:
        logger.error(f"Dataset analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/config")
async def get_configuration():
    """Get current configuration (non-sensitive)."""
    if not state.config:
        raise HTTPException(status_code=503, detail="Config not loaded")
    
    return {
        "app": {
            "name": state.config.app.name,
            "version": state.config.app.version
        },
        "model": {
            "llm_provider": state.config.model.llm.provider,
            "llm_model": state.config.model.llm.model_name,
            "embedding_provider": state.config.model.embedding.provider
        },
        "vector_store": {
            "provider": state.config.vector_store.provider
        },
        "agents": {
            "dataset_intelligence": state.config.agents.dataset_intelligence.enabled,
            "metadata": state.config.agents.metadata.enabled,
            "pattern": state.config.agents.pattern.enabled,
            "tag_suggestion": state.config.agents.tag_suggestion.enabled
        }
    }


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    config = get_config()
    
    uvicorn.run(
        "api.main:app",
        host=config.api.host,
        port=config.api.port,
        workers=config.api.workers,
        reload=config.app.debug
    )
