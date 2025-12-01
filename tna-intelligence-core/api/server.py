"""
FastAPI server for TNA Intelligence Core.

Provides RESTful API for accessing agents, models, and data services.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel as PydanticModel, Field
from typing import Optional, Dict, Any, List
import asyncio
from contextlib import asynccontextmanager

from config import get_global_config, Config
from models import get_global_model, BaseModel as LLMModel
from agents import DatasetIntelligenceAgent, create_dataset_intelligence_agent
from connectors import create_mysql_connector, create_clickhouse_connector
from rag import get_global_embedding_model, get_global_vector_store, create_retriever


# Global instances
config: Optional[Config] = None
llm_model: Optional[LLMModel] = None
dataset_agent: Optional[DatasetIntelligenceAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle management for FastAPI app."""
    global config, llm_model, dataset_agent
    
    # Startup: Load configuration and models
    print("🚀 Starting TNA Intelligence Core API...")
    
    try:
        # Load configuration
        config = get_global_config()
        print(f"✅ Configuration loaded")
        
        # Initialize model
        print(f"📦 Loading model: {config.model.name}...")
        llm_model = await get_global_model(config.model.model_dump())
        print(f"✅ Model loaded")
        
        # Initialize connectors
        print("🔌 Connecting to databases...")
        mysql_conn = await create_mysql_connector(config.databases['mysql'].model_dump())
        clickhouse_conn = await create_clickhouse_connector(config.databases['clickhouse'].model_dump())
        print("✅ Database connections established")
        
        # Initialize RAG components (optional)
        retriever = None
        if config.agents.get('dataset_intelligence', {}).get('enabled', True):
            try:
                print("🔍 Initializing RAG pipeline...")
                embedding_model = await get_global_embedding_model(config.embeddings.model_dump())
                vector_store = await get_global_vector_store(config.vector_store.model_dump())
                retriever = await create_retriever(embedding_model, vector_store, config.rag.model_dump())
                print("✅ RAG pipeline ready")
            except Exception as e:
                print(f"⚠️  RAG pipeline failed: {e} (continuing without RAG)")
        
        # Initialize agents
        print("🤖 Initializing agents...")
        dataset_agent = await create_dataset_intelligence_agent(
            model=llm_model,
            config=config.agents.get('dataset_intelligence', {}).model_dump(),
            mysql_connector=mysql_conn,
            clickhouse_connector=clickhouse_conn,
            retriever=retriever
        )
        print("✅ Agents initialized")
        
        print("✨ TNA Intelligence Core API is ready!")
        
    except Exception as e:
        print(f"❌ Startup failed: {e}")
        raise
    
    yield
    
    # Shutdown: Cleanup resources
    print("🛑 Shutting down TNA Intelligence Core API...")
    
    if llm_model:
        await llm_model.unload()
    
    print("✅ Shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="TNA Intelligence Core API",
    description="AI-powered data intelligence and analytics API for TNAflix",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
if config and config.api.cors and config.api.cors.get('enabled', True):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors.get('origins', ["*"]),
        allow_credentials=config.api.cors.get('allow_credentials', True),
        allow_methods=config.api.cors.get('allow_methods', ["*"]),
        allow_headers=config.api.cors.get('allow_headers', ["*"]),
    )


# Request/Response Models

class AgentQueryRequest(PydanticModel):
    """Request for agent query."""
    message: str = Field(..., description="User message/query")
    context: Optional[Dict[str, Any]] = Field(None, description="Optional context")


class AgentQueryResponse(PydanticModel):
    """Response from agent query."""
    content: str = Field(..., description="Agent response")
    status: str = Field(..., description="Agent status")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class VideoAnalysisRequest(PydanticModel):
    """Request for video analysis."""
    video_id: int = Field(..., description="Video ID to analyze")
    include_patterns: bool = Field(True, description="Include view patterns")
    include_heatmap: bool = Field(True, description="Include heatmap data")
    timerange: str = Field("30d", description="Time range for analysis")


class VideoAnalysisResponse(PydanticModel):
    """Response from video analysis."""
    video_id: int
    summary: str
    metadata: Dict[str, Any]
    patterns: Optional[Dict[str, Any]] = None
    heatmap: Optional[Dict[str, Any]] = None
    suggested_tags: List[Dict[str, Any]]
    insights: List[str]


class TagSuggestionRequest(PydanticModel):
    """Request for tag suggestions."""
    video_id: int = Field(..., description="Video ID")
    max_suggestions: int = Field(10, description="Maximum number of suggestions")


class HealthResponse(PydanticModel):
    """Health check response."""
    status: str
    version: str
    model_loaded: bool
    agents_ready: bool


# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "name": "TNA Intelligence Core API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    model_healthy = await llm_model.health_check() if llm_model else False
    agents_ready = dataset_agent is not None
    
    return HealthResponse(
        status="healthy" if (model_healthy and agents_ready) else "unhealthy",
        version="1.0.0",
        model_loaded=model_healthy,
        agents_ready=agents_ready
    )


@app.post("/api/v1/agent/query", response_model=AgentQueryResponse)
async def query_agent(request: AgentQueryRequest):
    """
    Query the dataset intelligence agent.
    
    Example: "Analyze video ID 123456"
    """
    if not dataset_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        response = await dataset_agent.run(
            user_message=request.message,
            context=request.context
        )
        
        return AgentQueryResponse(
            content=response.content,
            status=response.status.value,
            metadata=response.metadata
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent query failed: {str(e)}")


@app.post("/api/v1/video/analyze", response_model=VideoAnalysisResponse)
async def analyze_video(request: VideoAnalysisRequest):
    """
    Analyze a video with all available tools.
    
    Returns comprehensive analysis including metadata, patterns, heatmap,
    suggested tags, and insights.
    """
    if not dataset_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        # Build analysis query
        query_parts = [f"Analyze video ID {request.video_id}"]
        
        if request.include_patterns:
            query_parts.append(f"including view patterns over {request.timerange}")
        if request.include_heatmap:
            query_parts.append("and heatmap data")
        
        query_parts.append("Provide a comprehensive summary with insights and tag suggestions.")
        
        query = " ".join(query_parts)
        
        # Run agent
        response = await dataset_agent.run(user_message=query)
        
        # Parse response (simplified - in production, structure this better)
        return VideoAnalysisResponse(
            video_id=request.video_id,
            summary=response.content,
            metadata={},
            patterns={} if request.include_patterns else None,
            heatmap={} if request.include_heatmap else None,
            suggested_tags=[],
            insights=[]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/api/v1/video/{video_id}/insights")
async def get_video_insights(video_id: int, timerange: str = "30d"):
    """
    Get quick insights for a video.
    
    Lighter weight than full analysis.
    """
    if not dataset_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        query = f"Provide quick insights for video ID {video_id} over the last {timerange}"
        response = await dataset_agent.run(user_message=query)
        
        return {
            "video_id": video_id,
            "timerange": timerange,
            "insights": response.content
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get insights: {str(e)}")


@app.post("/api/v1/tags/suggest")
async def suggest_tags(request: TagSuggestionRequest):
    """
    Get tag suggestions for a video.
    """
    if not dataset_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        query = f"Suggest up to {request.max_suggestions} tags for video ID {request.video_id}"
        response = await dataset_agent.run(user_message=query)
        
        return {
            "video_id": request.video_id,
            "suggestions": response.content,
            "metadata": response.metadata
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tag suggestion failed: {str(e)}")


@app.get("/api/v1/patterns/{video_id}")
async def get_view_patterns(video_id: int, timerange: str = "30d"):
    """
    Get view patterns for a video.
    """
    if not dataset_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        query = f"Get view patterns for video ID {video_id} over {timerange}"
        response = await dataset_agent.run(user_message=query)
        
        return {
            "video_id": video_id,
            "timerange": timerange,
            "patterns": response.content
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get patterns: {str(e)}")


@app.post("/api/v1/model/generate")
async def generate_text(prompt: str, max_tokens: int = 512):
    """
    Direct model generation (for testing).
    """
    if not llm_model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        response = await llm_model.generate(prompt=prompt, max_tokens=max_tokens)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


# Run server
if __name__ == "__main__":
    import uvicorn
    
    # Load config to get port
    cfg = get_global_config()
    
    uvicorn.run(
        "server:app",
        host=cfg.api.host,
        port=cfg.api.port,
        reload=cfg.api.reload,
        workers=cfg.api.workers
    )
