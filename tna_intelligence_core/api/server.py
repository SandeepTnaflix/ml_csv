from __future__ import annotations

"""FastAPI wrapper exposing the dataset intelligence agent."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from tna_intelligence_core.agents.base_agent import AgentContext
from tna_intelligence_core.agents.dataset_intelligence_agent import DatasetIntelligenceAgent, DatasetQuery
from tna_intelligence_core.config import ConfigManager
from tna_intelligence_core.connectors import ClickHouseConnector, MySQLConnector, NextcloudConnector
from tna_intelligence_core.models.providers.open_source import QLoRAReadyModel
from tna_intelligence_core.pipelines.analysis_pipeline import AnalysisPipeline
from tna_intelligence_core.rag.embedding import DefaultEmbeddingProvider
from tna_intelligence_core.rag.rag_pipeline import RAGPipeline
from tna_intelligence_core.rag.vector_store import ChromaVectorStore


class DatasetRequest(BaseModel):
    """Request payload for the dataset intelligence endpoint."""

    video_id: str | None = None
    dataset_name: str | None = None
    limit: int = 1000


app = FastAPI(title='TNA Intelligence Core API')


@lru_cache(maxsize=1)
def build_pipeline() -> AnalysisPipeline:
    """Build and cache the analysis pipeline for reuse."""
    config_path = Path(__file__).resolve().parents[1] / 'configs' / 'default.yaml'
    cfg = ConfigManager(config_path)
    settings = cfg.load()

    embedding = DefaultEmbeddingProvider(dimension=settings['rag']['embedding_dimension'])
    vector_store = ChromaVectorStore(dimension=embedding.dimension)
    rag_pipeline = RAGPipeline(embedding_provider=embedding, vector_store=vector_store)

    mysql = MySQLConnector(**settings['connectors']['mysql']['params'])
    clickhouse = ClickHouseConnector(**settings['connectors']['clickhouse']['params'])
    nextcloud = NextcloudConnector(**settings['connectors']['nextcloud']['params'])

    model = QLoRAReadyModel(model_name=settings['modules']['model'].split(':')[-1])
    dataset_agent = DatasetIntelligenceAgent(
        model=model,
        rag_pipeline=rag_pipeline,
        mysql_connector=mysql,
        clickhouse_connector=clickhouse,
        nextcloud_connector=nextcloud,
    )
    return AnalysisPipeline(dataset_agent=dataset_agent)


@app.post('/dataset-intel')
async def dataset_intelligence(request: DatasetRequest) -> Dict[str, Any]:
    """Serve the dataset intelligence response for the given payload."""
    if not request.video_id and not request.dataset_name:
        raise HTTPException(status_code=400, detail='Provide video_id or dataset_name')

    pipeline = build_pipeline()
    context = AgentContext(request_id='api-request')
    query = DatasetQuery(
        video_id=request.video_id,
        dataset_name=request.dataset_name,
        limit=request.limit,
    )
    response = await pipeline.run_dataset_intelligence(query=query, context=context)
    return response.__dict__

