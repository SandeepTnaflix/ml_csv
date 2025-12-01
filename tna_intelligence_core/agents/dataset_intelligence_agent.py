from __future__ import annotations

"""Dataset intelligence agent implementation."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from .base_agent import AgentContext, AgentResponse, BaseAgent

if TYPE_CHECKING:
    from tna_intelligence_core.connectors.clickhouse import ClickHouseConnector
    from tna_intelligence_core.connectors.mysql import MySQLConnector
    from tna_intelligence_core.connectors.nextcloud import NextcloudConnector
    from tna_intelligence_core.models.providers.base import ModelAdapter, ModelResponse
    from tna_intelligence_core.rag.rag_pipeline import RAGPipeline


@dataclass(slots=True)
class DatasetQuery:
    """Input payload for the dataset intelligence agent."""

    video_id: Optional[str] = None
    dataset_name: Optional[str] = None
    limit: int = 1000
    top_k_rag: int = 8

    def as_prompt_fragment(self) -> str:
        """Return a deterministic text fragment for prompting."""
        target = self.video_id or self.dataset_name or 'unknown'
        return f'Focus target: {target} | limit={self.limit}'


class DatasetIntelligenceAgent(BaseAgent):
    """Summarise metadata + behavioral signals and propose analyst actions."""

    FUNCTION_SCHEMA: Dict[str, Any] = {
        'name': 'dataset_intelligence_summary',
        'description': 'Summarise patterns and recommend tags for a video or dataset.',
        'parameters': {
            'type': 'object',
            'properties': {
                'summary': {'type': 'string'},
                'correlations': {'type': 'array', 'items': {'type': 'string'}},
                'anomalies': {'type': 'array', 'items': {'type': 'string'}},
                'suggested_tags': {'type': 'array', 'items': {'type': 'string'}},
                'next_steps': {'type': 'array', 'items': {'type': 'string'}},
            },
            'required': ['summary', 'suggested_tags'],
        },
    }

    def __init__(
        self,
        *,
        model: 'ModelAdapter',
        rag_pipeline: 'RAGPipeline',
        mysql_connector: 'MySQLConnector',
        clickhouse_connector: 'ClickHouseConnector',
        nextcloud_connector: Optional['NextcloudConnector'] = None,
    ) -> None:
        super().__init__(model=model, rag_pipeline=rag_pipeline)
        self._mysql = mysql_connector
        self._clickhouse = clickhouse_connector
        self._nextcloud = nextcloud_connector

    async def run(
        self,
        *,
        query: DatasetQuery,
        context: AgentContext | None = None,
    ) -> AgentResponse:
        """Execute the dataset intelligence flow."""
        if not query.video_id and not query.dataset_name:
            raise ValueError('Provide either a video_id or a dataset_name')

        metadata_task = None
        if query.video_id:
            metadata_task = asyncio.create_task(
                self._mysql.fetch_video_metadata(video_id=query.video_id)
            )
        elif query.dataset_name:
            metadata_task = asyncio.create_task(
                self._mysql.fetch_dataset_record(dataset_name=query.dataset_name)
            )

        views_task = asyncio.create_task(
            self._clickhouse.fetch_view_patterns(
                identifier=query.video_id or query.dataset_name,
                limit=query.limit,
            )
        )
        rag_task = asyncio.create_task(
            self.rag_pipeline.similarity_search(
                query_text=query.as_prompt_fragment(),
                top_k=query.top_k_rag,
            )
        )

        metadata = await metadata_task if metadata_task else {}
        view_patterns = await views_task
        rag_snippets = await rag_task
        nextcloud_refs = []
        if self._nextcloud and query.video_id:
            nextcloud_refs = await self._nextcloud.fetch_artifacts(
                video_id=query.video_id,
            )

        signal_bundle = {
            'metadata': metadata,
            'view_patterns': view_patterns,
            'rag_snippets': rag_snippets,
            'supporting_files': nextcloud_refs,
        }

        prompt = self._build_prompt(signal_bundle=signal_bundle, query=query, context=context)
        model_response = await self.model.generate_response(
            prompt,
            functions=[self.FUNCTION_SCHEMA],
        )
        return self._format_response(signal_bundle, model_response)

    def _build_prompt(
        self,
        *,
        signal_bundle: Dict[str, Any],
        query: DatasetQuery,
        context: AgentContext | None,
    ) -> str:
        """Assemble a domain-aware prompt for the underlying model."""
        header = 'Dataset Intelligence Request'
        ctx_line = f"Request: {context.request_id}" if context else 'Request: adhoc'
        metadata = json.dumps(signal_bundle['metadata'], default=str)[:2000]
        view_patterns = json.dumps(signal_bundle['view_patterns'], default=str)[:2000]
        rag_refs = json.dumps(signal_bundle['rag_snippets'], default=str)[:2000]
        files = json.dumps(signal_bundle['supporting_files'], default=str)[:2000]
        prompt = (
            f"{header}
{ctx_line}
{query.as_prompt_fragment()}
"
            f"Metadata: {metadata}
"
            f"View patterns: {view_patterns}
"
            f"RAG snippets: {rag_refs}
"
            f"Supporting files: {files}
"
            'Deliver a structured JSON response calling the provided function.'
        )
        return prompt

    def _format_response(
        self,
        signal_bundle: Dict[str, Any],
        model_response: 'ModelResponse',
    ) -> AgentResponse:
        """Convert the model output into an AgentResponse."""
        payload: Dict[str, Any] = {
            'summary': 'Unable to derive summary',
            'correlations': [],
            'anomalies': [],
            'suggested_tags': [],
            'next_steps': [],
        }
        if model_response.function_call:
            payload.update(model_response.function_call.get('arguments', {}))
        elif model_response.text:
            payload['summary'] = model_response.text

        return AgentResponse(
            summary=payload['summary'],
            correlations=payload.get('correlations', []),
            anomalies=payload.get('anomalies', []),
            suggested_tags=payload.get('suggested_tags', []),
            next_steps=payload.get('next_steps', []),
            raw_model_output={'signals_used': list(signal_bundle.keys())},
        )
