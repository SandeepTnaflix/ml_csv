from __future__ import annotations

"""Bootstrap script demonstrating how to wire the MVP stack."""

import asyncio
from pathlib import Path

from tna_intelligence_core.config import ConfigManager
from tna_intelligence_core.connectors import ClickHouseConnector, MySQLConnector, NextcloudConnector
from tna_intelligence_core.models.providers.open_source import QLoRAReadyModel
from tna_intelligence_core.pipelines.analysis_pipeline import AnalysisPipeline
from tna_intelligence_core.pipelines.ingestion_pipeline import AsyncIngestionPipeline
from tna_intelligence_core.rag.embedding import DefaultEmbeddingProvider
from tna_intelligence_core.rag.rag_pipeline import RAGPipeline
from tna_intelligence_core.rag.vector_store import ChromaVectorStore
from tna_intelligence_core.agents.dataset_intelligence_agent import DatasetIntelligenceAgent, DatasetQuery
from tna_intelligence_core.agents.base_agent import AgentContext


async def main() -> None:
    """Load config and run a sample dataset intelligence request."""
    config_path = Path(__file__).resolve().parents[1] / 'configs' / 'default.yaml'
    cfg = ConfigManager(config_path)
    settings = cfg.load()

    embedding = DefaultEmbeddingProvider(dimension=settings['rag']['embedding_dimension'])
    vector_store = ChromaVectorStore(
        dimension=embedding.dimension,
        collection=settings['rag']['collection'],
    )
    rag_pipeline = RAGPipeline(embedding_provider=embedding, vector_store=vector_store)

    mysql = MySQLConnector(**settings['connectors']['mysql']['params'])
    clickhouse = ClickHouseConnector(**settings['connectors']['clickhouse']['params'])
    nextcloud = NextcloudConnector(**settings['connectors']['nextcloud']['params'])

    model = QLoRAReadyModel(
        model_name=settings['model_settings']['default_name'],
        temperature=settings['model_settings']['temperature'],
    )

    dataset_agent = DatasetIntelligenceAgent(
        model=model,
        rag_pipeline=rag_pipeline,
        mysql_connector=mysql,
        clickhouse_connector=clickhouse,
        nextcloud_connector=nextcloud,
    )
    analysis = AnalysisPipeline(dataset_agent=dataset_agent)
    ingestion = AsyncIngestionPipeline(
        clickhouse_connector=clickhouse,
        rag_pipeline=rag_pipeline,
    )

    await ingestion.ingest_dataset(dataset_name='view_patterns')

    query = DatasetQuery(video_id='vid_12345')
    context = AgentContext(request_id='demo-request')
    response = await analysis.run_dataset_intelligence(query=query, context=context)
    print(response)


if __name__ == '__main__':
    asyncio.run(main())
