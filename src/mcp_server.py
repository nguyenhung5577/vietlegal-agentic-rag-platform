"""
VietLegal MCP Server (Model Context Protocol).
──────────────────────────────────────────────
Exposes VietLegal's Hybrid Qdrant Retriever and Temporal Amendment Legal Graph
as standard MCP tools usable by LangGraph MCP adapters, Claude Desktop, or IDEs.

Run:
    python -m src.mcp_server
"""

from __future__ import annotations

import json
from typing import Optional

from mcp.server.fastmcp import FastMCP

from src.retriever import get_retriever

mcp = FastMCP("vietlegal-graphrag")


@mcp.tool()
def search_vietnamese_law(
    query: str,
    as_of_date: Optional[str] = None,
    top_k: int = 5,
    expand_graph: bool = True,
) -> str:
    """Search Vietnamese statutory law (Finance, Banking, Enterprise, Tax, Investment, Labor)
    using Qdrant Hybrid Search + Local Reranker + Temporal Amendment Consolidation.
    """
    retriever = get_retriever()
    results = retriever.retrieve(query, expand_links=expand_graph, as_of_date=as_of_date)[:top_k]
    payload = [
        {
            "article_id": r["id"],
            "doc_number": r["metadata"].get("number", ""),
            "doc_title": r["metadata"].get("title", ""),
            "article": r["metadata"].get("article", ""),
            "temporal_status": r["metadata"].get("temporal_status", "active"),
            "score": round(float(r.get("score", 0.0)), 4),
            "is_reference": bool(r.get("is_reference", False)),
            "amendments_count": len(r.get("amendments", [])),
            "text": r["text"][:2500],
        }
        for r in results
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


@mcp.tool()
def get_article_with_amendments(article_id: str, as_of_date: Optional[str] = None) -> str:
    """Return a statutory article consolidated with all chronological AMENDS / REPEALS / SUPPLEMENTS
    patches up to as_of_date (YYYY-MM-DD), plus structured diff metadata.
    """
    retriever = get_retriever()
    consolidated = retriever.legal_graph.consolidate_article(article_id, as_of_date=as_of_date)
    if not consolidated:
        return json.dumps({"error": f"Article not found in LegalGraph: {article_id}"}, ensure_ascii=False)
    return json.dumps(consolidated, ensure_ascii=False, indent=2)


@mcp.tool()
def traverse_legal_graph(article_id: str, max_neighbors: int = 6) -> str:
    """Inspect 1-hop typed legal relationships (AMENDS, REPEALS, CITES, RELATED_TO, GUIDES)
    connected to an article_id.
    """
    retriever = get_retriever()
    neighbors = retriever.legal_graph.expand_neighbors([article_id], max_neighbors=max_neighbors)
    payload = [
        {
            "node_id": item["node"].node_id,
            "relation": item["relation"],
            "direction": item["direction"],
            "doc_number": item["node"].doc_number,
            "article_title": item["node"].article_title,
            "effective_date": item["node"].effective_date,
        }
        for item in neighbors
    ]
    return json.dumps({"seed": article_id, "neighbors": payload}, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()
