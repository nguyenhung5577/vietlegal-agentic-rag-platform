"""
Temporal & Amendment-Aware Legal Property Graph.
────────────────────────────────────────────────
Stores statutory articles, appendices, and amendment patches in a lightweight
NetworkX DiGraph (serializable to JSON) with explicit typed edges:
  - AMENDS        (amendment_patch -> base article)
  - REPEALS       (amendment_patch -> base article)
  - SUPPLEMENTS   (amendment_patch -> base article)
  - REPLACES_TERM (amendment_patch -> base article)
  - SUPERSEDES    (new statute/article -> old statute/article)
  - CITES         (article -> referenced article)
  - RELATED_TO    (article -> cross-statute related article, e.g. from PhapDien)
  - GUIDES        (decree/circular -> parent law)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


AMENDMENT_EDGE_TYPES = frozenset({"AMENDS", "REPEALS", "SUPPLEMENTS", "REPLACES_TERM", "SUPERSEDES"})
REFERENCE_EDGE_TYPES = frozenset({"CITES", "RELATED_TO", "GUIDES"})

EDGE_PRIORITY = {
    "SUPERSEDES": 1.0,
    "REPEALS": 0.98,
    "AMENDS": 0.96,
    "SUPPLEMENTS": 0.94,
    "REPLACES_TERM": 0.90,
    "GUIDES": 0.85,
    "CITES": 0.82,
    "RELATED_TO": 0.80,
}


@dataclass
class GraphNode:
    node_id: str
    node_type: str  # "article" | "appendix" | "amendment_patch"
    doc_number: str
    doc_title: str
    article_title: str
    text: str
    effective_date: str = ""
    issued_date: str = ""
    status: str = "active"
    topic: str = ""
    subject: str = ""
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "doc_number": self.doc_number,
            "doc_title": self.doc_title,
            "article_title": self.article_title,
            "text": self.text,
            "effective_date": self.effective_date,
            "issued_date": self.issued_date,
            "status": self.status,
            "topic": self.topic,
            "subject": self.subject,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "GraphNode":
        return cls(**data)


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str
    effective_date: str = ""
    target_clauses: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "effective_date": self.effective_date,
            "target_clauses": self.target_clauses,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "GraphEdge":
        return cls(**data)


class LegalGraph:
    """In-memory directed legal property graph with JSON persistence.

    Uses pure-Python adjacency dicts (and optional NetworkX export) so it has
    zero mandatory runtime dependencies and millisecond traversal on CPU Spaces.
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, GraphNode] = {}
        self.out_edges: Dict[str, List[GraphEdge]] = {}
        self.in_edges: Dict[str, List[GraphEdge]] = {}
        self._edge_keys: set[Tuple[str, str, str]] = set()

    def add_node(self, node: GraphNode) -> None:
        self.nodes[node.node_id] = node
        self.out_edges.setdefault(node.node_id, [])
        self.in_edges.setdefault(node.node_id, [])

    def add_edge(self, edge: GraphEdge) -> None:
        key = (edge.source, edge.target, edge.relation)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.out_edges.setdefault(edge.source, []).append(edge)
        self.in_edges.setdefault(edge.target, []).append(edge)

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        return self.nodes.get(node_id)

    def get_incoming_amendments(
        self,
        article_id: str,
        as_of_date: Optional[str] = None,
    ) -> List[Tuple[GraphEdge, GraphNode]]:
        """Return all amendment/repeal patches affecting article_id, sorted by effective_date."""
        results: List[Tuple[GraphEdge, GraphNode]] = []
        for edge in self.in_edges.get(article_id, []):
            if edge.relation not in AMENDMENT_EDGE_TYPES:
                continue
            patch_node = self.nodes.get(edge.source)
            if patch_node is None:
                continue
            eff = edge.effective_date or patch_node.effective_date or patch_node.issued_date
            if as_of_date and eff and eff > as_of_date:
                continue
            results.append((edge, patch_node))

        results.sort(key=lambda item: (item[0].effective_date or item[1].effective_date or "", item[1].doc_number))
        return results

    def consolidate_article(
        self,
        article_id: str,
        as_of_date: Optional[str] = None,
    ) -> Optional[Dict]:
        """Assemble a temporal-aware consolidated view of an article plus structured diff records."""
        base = self.nodes.get(article_id)
        if base is None:
            return None

        amendments = self.get_incoming_amendments(article_id, as_of_date=as_of_date)
        relations = {edge.relation for edge, _ in amendments}

        if "SUPERSEDES" in relations:
            status = "superseded"
        elif "REPEALS" in relations:
            status = "partially_repealed"
        elif relations & {"AMENDS", "SUPPLEMENTS", "REPLACES_TERM"}:
            status = "amended"
        else:
            status = base.status or "active"

        amendment_records: List[Dict] = []
        sections = [base.text.strip()]

        for edge, patch in amendments:
            eff_label = edge.effective_date or patch.effective_date or patch.issued_date or "không rõ ngày"
            clauses_label = f" (Khoản/Điểm: {', '.join(edge.target_clauses)})" if edge.target_clauses else ""
            header = (
                f"\n--- [{edge.relation}] CẬP NHẬT HIỆU LỰC TỪ {eff_label} "
                f"THEO {patch.doc_title} ({patch.doc_number}){clauses_label} ---"
            )
            sections.append(f"{header}\n{patch.text.strip()}")
            amendment_records.append(
                {
                    "patch_id": patch.node_id,
                    "relation": edge.relation,
                    "source_doc_number": patch.doc_number,
                    "source_doc_title": patch.doc_title,
                    "effective_date": eff_label,
                    "target_clauses": edge.target_clauses,
                    "patch_text": patch.text.strip(),
                    "note": edge.note,
                }
            )

        return {
            "article_id": base.node_id,
            "doc_number": base.doc_number,
            "doc_title": base.doc_title,
            "article_title": base.article_title,
            "status": status,
            "effective_date": base.effective_date,
            "base_text": base.text.strip(),
            "consolidated_text": "\n".join(sections),
            "amendments": amendment_records,
            "metadata": {
                **base.metadata,
                "temporal_status": status,
                "amendment_count": len(amendment_records),
                "amended_by": [a["source_doc_number"] for a in amendment_records],
            },
        }

    def expand_neighbors(
        self,
        seed_ids: Iterable[str],
        relations: Optional[set[str]] = None,
        max_neighbors: int = 6,
    ) -> List[Dict]:
        """Traverse 1-hop outgoing and incoming legal relationships from seed_ids."""
        seeds = set(seed_ids)
        allowed = relations or (AMENDMENT_EDGE_TYPES | REFERENCE_EDGE_TYPES)
        candidates: Dict[str, Dict] = {}

        for sid in seeds:
            for edge in self.out_edges.get(sid, []):
                if edge.relation not in allowed or edge.target in seeds:
                    continue
                target_node = self.nodes.get(edge.target)
                if not target_node:
                    continue
                priority = EDGE_PRIORITY.get(edge.relation, 0.75)
                if edge.target not in candidates or priority > candidates[edge.target]["priority"]:
                    candidates[edge.target] = {
                        "node": target_node,
                        "relation": edge.relation,
                        "direction": "outgoing",
                        "from_id": sid,
                        "priority": priority,
                    }

            for edge in self.in_edges.get(sid, []):
                if edge.relation not in allowed or edge.source in seeds:
                    continue
                source_node = self.nodes.get(edge.source)
                if not source_node:
                    continue
                priority = EDGE_PRIORITY.get(edge.relation, 0.75)
                if edge.source not in candidates or priority > candidates[edge.source]["priority"]:
                    candidates[edge.source] = {
                        "node": source_node,
                        "relation": edge.relation,
                        "direction": "incoming",
                        "from_id": sid,
                        "priority": priority,
                    }

        ranked = sorted(candidates.values(), key=lambda x: x["priority"], reverse=True)
        return ranked[:max_neighbors]

    def stats(self) -> Dict:
        rel_counts: Dict[str, int] = {}
        total_edges = 0
        for edges in self.out_edges.values():
            for e in edges:
                rel_counts[e.relation] = rel_counts.get(e.relation, 0) + 1
                total_edges += 1
        node_types: Dict[str, int] = {}
        for n in self.nodes.values():
            node_types[n.node_type] = node_types.get(n.node_type, 0) + 1
        return {
            "total_nodes": len(self.nodes),
            "total_edges": total_edges,
            "node_types": node_types,
            "edge_types": rel_counts,
        }

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for edges in self.out_edges.values() for e in edges],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LegalGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        graph = cls()
        for raw_node in data.get("nodes", []):
            graph.add_node(GraphNode.from_dict(raw_node))
        for raw_edge in data.get("edges", []):
            graph.add_edge(GraphEdge.from_dict(raw_edge))
        return graph

    def to_networkx(self):
        import networkx as nx

        g = nx.DiGraph()
        for nid, node in self.nodes.items():
            g.add_node(nid, **node.to_dict())
        for edges in self.out_edges.values():
            for e in edges:
                g.add_edge(e.source, e.target, **e.to_dict())
        return g
