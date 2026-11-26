"""
VietLegal v2.0 FastAPI Backend.
───────────────────────────────
Production REST + Server-Sent Events (SSE) API exposing:
  - GET  /health
  - POST /v1/query          (full LangGraph execution + verification report + amendments)
  - POST /v1/query/stream   (SSE streaming answer + trace events)
  - GET  /v1/article/{id}   (consolidated article + chronological amendment diff)
  - GET  /v1/graph/{id}     (1-hop typed legal subgraph)

Run:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent import run_query_pipeline, stream_query_pipeline
from src.retriever import get_retriever

app = FastAPI(
    title="VietLegal Temporal Agentic GraphRAG API",
    version="2.0.0",
    description="Vietnamese Legal Research & Temporal Compliance API backed by LangGraph, Qdrant Hybrid, and LegalPropertyGraph.",
)


class ChatTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    as_of_date: Optional[str] = Field(None, description="Optional YYYY-MM-DD legal effective date")
    chat_history: List[ChatTurn] = Field(default_factory=list)
    retrieval_only: bool = False


@app.get("/health")
def health() -> Dict:
    retriever = get_retriever()
    return {
        "status": "ok",
        "graph_stats": retriever.legal_graph.stats(),
        "reranker_backend": retriever.reranker.backend_name,
    }


@app.post("/v1/query")
def query_endpoint(req: QueryRequest) -> Dict:
    history = [turn.model_dump() for turn in req.chat_history]
    return run_query_pipeline(
        query=req.query,
        as_of_date=req.as_of_date,
        chat_history=history,
        retrieval_only=req.retrieval_only,
    )


@app.post("/v1/query/stream")
def query_stream_endpoint(req: QueryRequest):
    history = [turn.model_dump() for turn in req.chat_history]

    def event_generator():
        for event in stream_query_pipeline(
            query=req.query,
            as_of_date=req.as_of_date,
            chat_history=history,
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/v1/article/{article_id}")
def get_article(article_id: str, as_of_date: Optional[str] = None) -> Dict:
    retriever = get_retriever()
    consolidated = retriever.legal_graph.consolidate_article(article_id, as_of_date=as_of_date)
    if not consolidated:
        raise HTTPException(status_code=404, detail=f"Article not found: {article_id}")
    return consolidated


@app.get("/v1/graph/{article_id}")
def get_subgraph(article_id: str, max_neighbors: int = 8) -> Dict:
    retriever = get_retriever()
    node = retriever.legal_graph.get_node(article_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node not found: {article_id}")
    neighbors = retriever.legal_graph.expand_neighbors([article_id], max_neighbors=max_neighbors)
    return {
        "center": node.to_dict(),
        "neighbors": [
            {
                "node_id": n["node"].node_id,
                "relation": n["relation"],
                "direction": n["direction"],
                "doc_number": n["node"].doc_number,
                "article_title": n["node"].article_title,
                "effective_date": n["node"].effective_date,
            }
            for n in neighbors
        ],
    }
