"""
VietLegal v2.0 Unified Index & Legal Graph Builder.
───────────────────────────────────────────────────
Builds:
  1. Qdrant Local/Cloud Hybrid Collection (Dense MRL/INT8 + Sparse IDF + Temporal Payload)
  2. Temporal & Amendment-Aware LegalPropertyGraph (data/legal_graph.json)

Supports indexing:
  - Local 2020-2026 Markdown statutes (data/markdown/) with AmendmentClauseParser
  - Optional Hugging Face PhapDien 8-topic corpus (jasongyn/vietlegal-graphrag-corpus)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sentence_transformers import SentenceTransformer

import src.config as config
from src.ingest import HierarchicalLegalIngestor, LegalNode, _safe_id
from src.legal_graph import GraphEdge, GraphNode, LegalGraph
from src.qdrant_store import QdrantHybridStore

os.environ.setdefault("HF_HOME", str(Path(config.MODEL_CACHE_DIR).parent / "huggingface"))


class LegalIndexBuilder:
    def __init__(self, rebuild: bool = False, device: Optional[str] = None) -> None:
        self.rebuild = rebuild
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            num_cores = min(config.MAX_CPU_CORES, os.cpu_count() or config.MAX_CPU_CORES)
            torch.set_num_threads(num_cores)

        print(f"Loading embedding model: {config.EMBEDDING_MODEL_NAME} on {self.device}...")
        truncate_dim = config.EMBEDDING_DIM if config.EMBEDDING_DIM > 0 else None
        self.embed_model = SentenceTransformer(
            config.EMBEDDING_MODEL_NAME,
            device=self.device,
            cache_folder=config.MODEL_CACHE_DIR,
            truncate_dim=truncate_dim,
            trust_remote_code=True,
        )
        dim_fn = getattr(self.embed_model, "get_embedding_dimension", self.embed_model.get_sentence_embedding_dimension)
        self.dense_dim = int(dim_fn())
        print(f"Embedding dimension: {self.dense_dim}")

        self.store = QdrantHybridStore()
        self.store.ensure_collection(dense_dim=self.dense_dim, recreate=rebuild)

    def _load_phapdien_nodes_and_edges(
        self,
        dataset_repo: str,
        graph: LegalGraph,
        max_rows: Optional[int] = None,
    ) -> List[LegalNode]:
        from datasets import load_dataset

        print(f"Loading PhapDien corpus from Hugging Face: {dataset_repo}...")
        ds_dict = load_dataset(dataset_repo)
        all_rows = []
        for split_name in ds_dict:
            all_rows.extend(ds_dict[split_name])
        if max_rows:
            all_rows = all_rows[:max_rows]

        nodes: List[LegalNode] = []
        for row in all_rows:
            art_id = str(row["article_id"])
            safe_art_id = _safe_id(art_id)
            doc_num = str(row.get("doc_number") or "")
            topic_num = str(row.get("topic_number") or "")
            topic_vi = str(row.get("topic_title_vi") or "")
            subject_vi = str(row.get("subject_title_vi") or "")
            art_title = str(row.get("article_title") or art_id)
            content = str(row.get("content_text") or "").strip()
            eff_date = str(row.get("effective_date") or "")

            if not content:
                continue

            contextual_text = (
                f"[{topic_vi} — {subject_vi}] [{doc_num or art_id}] [{art_title}]\n{content}"
            )
            meta = {
                "type": "legal_document",
                "number": doc_num,
                "title": subject_vi or topic_vi,
                "topic_number": topic_num,
                "topic_title_vi": topic_vi,
                "subject_title_vi": subject_vi,
                "chapter": str(row.get("chapter_title") or ""),
                "article": art_title,
                "article_id": safe_art_id,
                "chunk_type": "article",
                "effective_date": eff_date,
                "status": "active",
                "source": "phapdien_moj",
            }
            nodes.append(LegalNode(text=contextual_text[:2400], metadata=meta, article_id=f"{safe_art_id}_C1"))

            if safe_art_id not in graph.nodes:
                graph.add_node(
                    GraphNode(
                        node_id=safe_art_id,
                        node_type="article",
                        doc_number=doc_num,
                        doc_title=subject_vi or topic_vi,
                        article_title=art_title,
                        text=content,
                        effective_date=eff_date,
                        status="active",
                        topic=topic_vi,
                        subject=subject_vi,
                        metadata=meta,
                    )
                )

        # Second pass: add official MoJ RELATED_TO edges
        for row in all_rows:
            src_id = _safe_id(str(row["article_id"]))
            for rel in row.get("related_article_ids") or []:
                tgt_id = _safe_id(str(rel))
                if src_id in graph.nodes and tgt_id in graph.nodes and src_id != tgt_id:
                    graph.add_edge(GraphEdge(source=src_id, target=tgt_id, relation="RELATED_TO"))

        print(f"Loaded {len(nodes):,} PhapDien nodes into unified corpus.")
        return nodes

    def build_and_save(
        self,
        include_phapdien: bool = False,
        phapdien_repo: str = "jasongyn/vietlegal-graphrag-corpus",
        max_phapdien_rows: Optional[int] = None,
    ) -> Dict:
        print("Ingesting local 2020-2026 Markdown statutes & Amendment Patches...")
        ingestor = HierarchicalLegalIngestor(config.INPUT_DIR)
        nodes, graph = ingestor.build_local_graph(config.INPUT_DIR)

        if include_phapdien:
            pd_nodes = self._load_phapdien_nodes_and_edges(
                dataset_repo=phapdien_repo,
                graph=graph,
                max_rows=max_phapdien_rows,
            )
            nodes.extend(pd_nodes)

        print(f"Encoding {len(nodes):,} chunks with {config.EMBEDDING_MODEL_NAME}...")
        texts = [n.text for n in nodes]
        chunk_ids = [n.article_id for n in nodes]
        metadatas = [n.metadata for n in nodes]

        vectors = self.embed_model.encode(
            texts,
            batch_size=config.EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        print(f"Upserting {len(chunk_ids):,} hybrid (Dense+Sparse) points into Qdrant...")
        self.store.upsert_chunks(
            chunk_ids=chunk_ids,
            texts=texts,
            dense_vectors=vectors.tolist(),
            metadatas=metadatas,
        )

        graph.save(config.LEGAL_GRAPH_PATH)
        stats = {
            "qdrant_points": self.store.count(),
            "graph_stats": graph.stats(),
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "dense_dim": self.dense_dim,
        }
        print(f"Index & LegalGraph successfully persisted: {stats}")
        return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VietLegal v2.0 Qdrant Hybrid Index & LegalGraph.")
    parser.add_argument("--rebuild", action="store_true", help="Recreate the Qdrant collection from scratch.")
    parser.add_argument("--include-phapdien", action="store_true", help="Merge 8-topic PhapDien HF corpus.")
    parser.add_argument("--phapdien-repo", default="jasongyn/vietlegal-graphrag-corpus")
    parser.add_argument("--max-phapdien-rows", type=int, default=None)
    args = parser.parse_args()

    builder = LegalIndexBuilder(rebuild=args.rebuild)
    builder.build_and_save(
        include_phapdien=args.include_phapdien,
        phapdien_repo=args.phapdien_repo,
        max_phapdien_rows=args.max_phapdien_rows,
    )


if __name__ == "__main__":
    main()
