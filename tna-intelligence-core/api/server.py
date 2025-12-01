"""
FastAPI server for TNA Intelligence Core.
"""

import asyncio
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from config import get_config
from agents.dataset_intelligence_agent import DatasetIntelligenceAgent
from models.model_factory import create_model


# Request/Response models
class AnalyzeRequest(BaseModel):
    """Request model for dataset analysis."""
    video_id: Optional[str] = None
    dataset_name: Optional[str] = None
    time_range: Optional[Dict[str, str]] = None
    additional_params: Optional[Dict[str, Any]] = None


class AnalyzeResponse(BaseModel):
    """Response model for dataset analysis."""
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None


# Initialize FastAPI app
app = FastAPI(
    title="TNA Intelligence Core API",
    description="Modular AI agent system for dataset intelligence",
    version="1.0.0"
)

# CORS middleware
config = get_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance (initialized on startup)
agent: Optional[DatasetIntelligenceAgent] = None


@app.on_event("startup")
async def startup():
    """Initialize agent on startup."""
    global agent
    model = create_model()
    agent = DatasetIntelligenceAgent(model=model)
    print("Dataset Intelligence Agent initialized")


@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown."""
    global agent
    if agent:
        # Close connections
        if agent.mysql.is_connected():
            await agent.mysql.disconnect()
        if agent.clickhouse.is_connected():
            await agent.clickhouse.disconnect()
    print("Shutting down...")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "TNA Intelligence Core",
        "version": "1.0.0",
        "status": "operational"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "agent_initialized": agent is not None
    }


@app.post("/api/v1/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    """
    Analyze a video or dataset.
    
    Args:
        request: Analysis request with video_id or dataset_name
        
    Returns:
        Comprehensive analysis results
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    if not request.video_id and not request.dataset_name:
        raise HTTPException(
            status_code=400,
            detail="Either video_id or dataset_name is required"
        )
    
    try:
        input_data = {
            "video_id": request.video_id,
            "dataset_name": request.dataset_name
        }
        
        kwargs = {}
        if request.time_range:
            kwargs["time_range"] = (
                request.time_range.get("start"),
                request.time_range.get("end")
            )
        if request.additional_params:
            kwargs.update(request.additional_params)
        
        results = await agent.execute(input_data, **kwargs)
        
        return AnalyzeResponse(
            success=True,
            data=results
        )
    
    except Exception as e:
        return AnalyzeResponse(
            success=False,
            data={},
            error=str(e)
        )


@app.get("/api/v1/functions")
async def get_functions():
    """
    Get available functions for the agent.
    
    Returns:
        List of available functions
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    return {
        "functions": agent.get_available_functions()
    }


if __name__ == "__main__":
    config = get_config()
    uvicorn.run(
        "api.server:app",
        host=config.api.host,
        port=config.api.port,
        log_level=config.api.log_level,
        workers=config.api.workers if config.api.workers > 1 else 1
    )
