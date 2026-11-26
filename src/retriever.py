"""
VietLegal v2.0 Temporal & Graph-Aware Hybrid Legal Retriever.
─────────────────────────────────────────────────────────────
Pipeline:
  1. Exact Statute/Article Lookup (ALWAYS consolidated with incoming AMENDS/REPEALS patches!)
  2. Qdrant Unified Hybrid Search (Dense MRL + Sparse IDF + Optional Topic/Temporal Filters)
  3. Local ONNX / Torch / Optional Cohere Cross-Encoder Reranking
  4. Consolidated Article Assembly (base article + chronological amendments/repeals)
  5. 1-Hop LegalPropertyGraph Expansion (AMENDS, REPEALS, CITES, RELATED_TO, GUIDES)

All legacy hardcoded demo shortcuts (e.g., wants_education) have been removed.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import src.config as config
from src.ingest import HierarchicalLegalIngestor
from src.legal_graph import LegalGraph
from src.local_reranker import RerankerService
from src.qdrant_store import QdrantHybridStore


_retriever_instance: Optional["LegalRetriever"] = None


def get_retriever() -> "LegalRetriever":
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = LegalRetriever()
    return _retriever_instance


def _normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFD", value or "")
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", value.lower()).strip()


def _format_results(results: list) -> List[str]:
    formatted = []
    for res in results:
        type_prefix = "KẾT QUẢ CHÍNH" if not res.get("is_reference") else "VĂN BẢN DẪN CHIẾU / LIÊN QUAN"
        meta = res["metadata"]
        doc_name = meta.get("title", meta.get("number", ""))
        doc_num = meta.get("number", "")
        status = meta.get("temporal_status", meta.get("status", "active"))
        amended_by = meta.get("amended_by", [])
        status_note = f" | Trạng thái hiệu lực: {status}" + (
            f" (Sửa đổi/Bãi bỏ bởi: {', '.join(amended_by)})" if amended_by else ""
        )
        header = f"=== {type_prefix}: {doc_name} - {meta.get('article')} ==="
        content = (
            f"{header}\n"
            f"Tên văn bản: {doc_name} (số hiệu: {doc_num}){status_note}\n"
            f"Tiêu đề điều: {meta.get('article')}\n"
            f"Nội dung luật:\n{res['text']}\n"
            f"====================================\n"
        )
        formatted.append(content)
    return formatted


class LegalRetriever:
    def __init__(self) -> None:
        self.legal_graph = self._load_or_build_graph()
        self._build_exact_lookup_indexes()

        self._store: Optional[QdrantHybridStore] = None
        self._embed_model = None
        self._query_vec_cache: Dict[str, List[float]] = {}
        self.reranker = RerankerService()

    def _load_or_build_graph(self) -> LegalGraph:
        graph_path = Path(config.LEGAL_GRAPH_PATH)
        if graph_path.exists():
            return LegalGraph.load(graph_path)
        ingestor = HierarchicalLegalIngestor(config.INPUT_DIR)
        _, graph = ingestor.build_local_graph(config.INPUT_DIR)
        return graph

    def _build_exact_lookup_indexes(self) -> None:
        self.article_number_index: Dict[str, List[str]] = {}
        self.node_doc_text: Dict[str, str] = {}
        self.appendix_index: Dict[str, List[str]] = {}
        self.canonical_article_map: Dict[tuple[str, str], str] = {}
        self.phapdien_to_canonical: Dict[str, str] = {}

        for nid, node in self.legal_graph.nodes.items():
            if node.node_type == "amendment_patch":
                continue
            # Avoid indexing PhapDien topic-prefixed IDs like "Điều 26.2.NĐ.8.35" as Article 26
            m = re.search(r"Điều\s+(\d+[a-z]?)\.(?!\d)", node.article_title, re.IGNORECASE)
            if m:
                art_num = m.group(1).lower()
                self.article_number_index.setdefault(art_num, []).append(nid)
                if node.node_type == "article" and not nid.startswith("Điều_") and node.doc_number:
                    self.canonical_article_map[(_normalize_text(node.doc_number), art_num)] = nid

            doc_text = " ".join(
                [node.doc_title, node.doc_number, node.article_title, node.topic, node.subject]
            )
            self.node_doc_text[nid] = _normalize_text(doc_text)

            if node.node_type == "appendix":
                key = _normalize_text(f"{node.doc_number} {node.article_title}")
                self.appendix_index.setdefault(key, []).append(nid)

        # Map PhapDien duplicate articles (e.g. Điều_12_1_LQ_31) to canonical amendment-aware nodes (59_2020_QH14_A31)
        for nid, node in self.legal_graph.nodes.items():
            if node.node_type != "article" or not nid.startswith("Điều_") or not node.doc_number:
                continue
            pd_m = re.search(r"Điều\s+\d+\.\d+\.[A-ZĐ]+(?:\.\d+)*\.(\d+[a-z]?)\b", node.article_title, re.IGNORECASE)
            if pd_m:
                canonical_id = self.canonical_article_map.get((_normalize_text(node.doc_number), pd_m.group(1).lower()))
                if canonical_id:
                    self.phapdien_to_canonical[nid] = canonical_id

    def _canonicalize_node_id(self, node_id: str) -> str:
        return self.phapdien_to_canonical.get(node_id, node_id)

    def _extract_hit_base_id(self, hit: Dict) -> str:
        meta = hit.get("metadata", {})
        if meta.get("chunk_type") == "amendment_patch" and meta.get("target_article_id"):
            raw_id = str(meta["target_article_id"])
        else:
            raw_id = str(meta.get("article_id") or hit["id"].split("_C")[0])
        return self._canonicalize_node_id(raw_id)

    @staticmethod
    def _query_tokens(text: str) -> set[str]:
        stopwords = {
            "dieu", "khoan", "diem", "luat", "nghi", "dinh", "thong", "tu", "quy", "cua", "theo",
            "nhu", "the", "nao", "bao", "nhieu", "trong", "phai", "duoc", "cac", "nhung", "voi",
            "cho", "khi", "sau", "truoc", "nay", "ve", "va", "hoac", "hay", "khong", "co", "la",
            "tai", "den", "tu", "mot", "hai", "ba", "nam", "ngay", "hien", "hanh", "sua", "doi",
        }
        norm = _normalize_text(text)
        return {
            tok
            for tok in re.findall(r"\d+/\d+/[a-z0-9-]+|[a-z0-9]{2,}", norm)
            if tok not in stopwords and not tok.isdigit()
        }

    @staticmethod
    def _should_include_standalone(queries: List[str], standalone_query: str) -> bool:
        sq = (standalone_query or "").strip()
        if not sq or sq in queries:
            return False
        if len(queries) < 2:
            return True
        # Only pay for a 3rd embedding+search pass if standalone_query carries a statute/article ID absent from sub-queries
        sq_norm = _normalize_text(sq)
        joined_norm = _normalize_text(" ".join(queries))
        sq_codes = set(re.findall(r"\b\d{1,4}/\d{4}/[a-z0-9-]+\b|\bdieu\s+\d+[a-z]?\b", sq_norm))
        return any(code not in joined_norm for code in sq_codes)

    def _ensure_qdrant_and_embedder(self):
        if self._store is None:
            self._store = QdrantHybridStore()
        if self._embed_model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            truncate_dim = config.EMBEDDING_DIM if config.EMBEDDING_DIM > 0 else None
            self._embed_model = SentenceTransformer(
                config.EMBEDDING_MODEL_NAME,
                device=device,
                cache_folder=config.MODEL_CACHE_DIR,
                truncate_dim=truncate_dim,
                trust_remote_code=True,
            )
        return self._store, self._embed_model

    def _encode_queries(self, queries: List[str]) -> List[List[float]]:
        _, embed_model = self._ensure_qdrant_and_embedder()
        missing = [q for q in queries if q not in self._query_vec_cache]
        if missing:
            try:
                vecs = embed_model.encode(missing, prompt_name="query", normalize_embeddings=True, show_progress_bar=False)
            except Exception:
                vecs = embed_model.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            if len(self._query_vec_cache) > 128:
                self._query_vec_cache.clear()
            for q, v in zip(missing, vecs.tolist()):
                self._query_vec_cache[q] = v
        return [self._query_vec_cache[q] for q in queries]

    def _encode_query(self, query: str) -> List[float]:
        return self._encode_queries([query])[0]

    def retrieve_multi(
        self,
        queries: List[str],
        standalone_query: str = "",
        expand_links: bool = True,
        as_of_date: Optional[str] = None,
        topic_numbers: Optional[Iterable[str]] = None,
    ) -> List[Dict]:
        """Batch-encode all sub-queries, pool fairly across sub-queries, deduplicate canonical articles, and rerank ONCE."""
        if not queries:
            return []
        if len(queries) == 1:
            return self.retrieve(
                queries[0],
                expand_links=expand_links,
                as_of_date=as_of_date,
                topic_numbers=topic_numbers,
            )

        articles: Dict[str, Dict] = {}
        lookup_queries = list(queries)
        if standalone_query and standalone_query.strip() and standalone_query.strip() not in lookup_queries:
            lookup_queries.append(standalone_query.strip())

        for q_idx, q in enumerate(lookup_queries):
            for base_id in self._resolve_exact_articles(q):
                base_id = self._canonicalize_node_id(base_id)
                if base_id not in articles:
                    art = self._build_article_result(
                        base_id,
                        score=1.25,
                        as_of_date=as_of_date,
                        retrieval_reason="exact_article_lookup",
                    )
                    if art:
                        art["matched_queries"] = [q_idx] if q_idx < len(queries) else []
                        articles[base_id] = art
                elif q_idx < len(queries) and q_idx not in articles[base_id].get("matched_queries", []):
                    articles[base_id].setdefault("matched_queries", []).append(q_idx)
            for base_id in self._resolve_exact_appendices(q):
                base_id = self._canonicalize_node_id(base_id)
                if base_id not in articles:
                    art = self._build_article_result(
                        base_id,
                        score=1.15,
                        as_of_date=as_of_date,
                        retrieval_reason="exact_appendix_lookup",
                    )
                    if art:
                        art["matched_queries"] = [q_idx] if q_idx < len(queries) else []
                        articles[base_id] = art

        # Only add standalone_query as an extra vector/sparse search pass if it carries a statute/article code missing from sub-queries
        effective_queries = list(queries)
        if self._should_include_standalone(queries, standalone_query):
            effective_queries.append(standalone_query.strip())

        store, _ = self._ensure_qdrant_and_embedder()
        if store.count() > 0:
            qvecs = self._encode_queries(effective_queries)
            pooled_hits: Dict[str, Dict] = {}
            hit_counts: Dict[str, int] = {}
            matched_queries: Dict[str, List[int]] = {}
            per_query_ranked: List[List[str]] = []

            for q_idx, (q, qvec) in enumerate(zip(effective_queries, qvecs)):
                hits = store.hybrid_search(
                    query_text=q,
                    query_dense_vector=qvec,
                    top_k=config.TOP_K_RETRIEVE,
                    topic_numbers=topic_numbers,
                )
                seen_in_q: List[str] = []
                seen_set: set[str] = set()
                for h in hits:
                    key = self._extract_hit_base_id(h)
                    if key in seen_set:
                        continue
                    seen_set.add(key)
                    seen_in_q.append(key)

                    hit_counts[key] = hit_counts.get(key, 0) + 1
                    if q_idx < len(queries):
                        mq = matched_queries.setdefault(key, [])
                        if q_idx not in mq:
                            mq.append(q_idx)

                    score = float(h["score"])
                    if key not in pooled_hits or score > pooled_hits[key]["score"]:
                        pooled_hits[key] = {**h, "canonical_id": key, "score": score}
                per_query_ranked.append(seen_in_q)

            # Mild consensus boost without letting one facet starve another
            for key, item in pooled_hits.items():
                if hit_counts.get(key, 1) > 1:
                    item["score"] += 0.08 * min(hit_counts[key] - 1, 2)

            # Round-robin balanced pool across sub-queries so every facet enters the rerank pool
            top_pool: List[Dict] = []
            pool_seen: set[str] = set()
            max_depth = max((len(lst) for lst in per_query_ranked), default=0)
            for depth in range(max_depth):
                for q_list in per_query_ranked:
                    if depth < len(q_list):
                        key = q_list[depth]
                        if key not in pool_seen and key in pooled_hits:
                            pool_seen.add(key)
                            top_pool.append(pooled_hits[key])
                            if len(top_pool) >= config.RERANK_POOL_SIZE:
                                break
                if len(top_pool) >= config.RERANK_POOL_SIZE:
                    break

            rerank_query = standalone_query or queries[0]
            reranked = self.reranker.rerank(rerank_query, top_pool, top_n=config.TOP_K_RERANK)

            # Ensure at least top-2 canonical hits from each sub-query survive reranking on multi-part queries
            reranked_ids = {h.get("canonical_id") or self._extract_hit_base_id(h) for h in reranked}
            for q_idx in range(len(queries)):
                preserved = 0
                for key in per_query_ranked[q_idx][:4]:
                    if key in reranked_ids:
                        preserved += 1
                    elif key in pooled_hits and preserved < 2:
                        reranked.append(
                            {
                                **pooled_hits[key],
                                "score": max(float(pooled_hits[key]["score"]), 0.42),
                                "reranker": f"{self.reranker.backend_name}+facet",
                            }
                        )
                        reranked_ids.add(key)
                        preserved += 1
                    if preserved >= 2:
                        break

            for hit in reranked:
                base_id = hit.get("canonical_id") or self._extract_hit_base_id(hit)
                if base_id not in articles:
                    art = self._build_article_result(
                        base_id,
                        score=float(hit.get("score", 0.0)),
                        as_of_date=as_of_date,
                        retrieval_reason=f"hybrid+{hit.get('reranker', 'rrf')}",
                    )
                    if art:
                        art["matched_queries"] = list(matched_queries.get(base_id, []))
                        articles[base_id] = art
                else:
                    existing_mq = articles[base_id].setdefault("matched_queries", [])
                    for qi in matched_queries.get(base_id, []):
                        if qi not in existing_mq:
                            existing_mq.append(qi)

        if expand_links and articles:
            self._expand_graph_neighbors(
                articles,
                as_of_date=as_of_date,
                query_text=standalone_query or " ".join(queries),
            )

        return sorted(articles.values(), key=lambda x: x["score"], reverse=True)

    def _build_article_result(
        self,
        article_id: str,
        score: float,
        as_of_date: Optional[str] = None,
        is_reference: bool = False,
        referenced_by: str = "",
        retrieval_reason: str = "hybrid_rerank",
    ) -> Optional[Dict]:
        consolidated = self.legal_graph.consolidate_article(article_id, as_of_date=as_of_date)
        if not consolidated:
            return None
        meta = {
            **consolidated["metadata"],
            "number": consolidated["doc_number"],
            "title": consolidated["doc_title"],
            "article": consolidated["article_title"],
            "article_id": consolidated["article_id"],
            "effective_date": consolidated["effective_date"],
            "temporal_status": consolidated["status"],
        }
        m = re.search(r"Điều\s+(\d+[a-z]?)\b", consolidated["article_title"], re.IGNORECASE)
        if m:
            meta["article_number"] = m.group(1)

        return {
            "id": consolidated["article_id"],
            "metadata": meta,
            "text": consolidated["consolidated_text"],
            "base_text": consolidated["base_text"],
            "amendments": consolidated["amendments"],
            "score": float(score),
            "is_reference": is_reference,
            "referenced_by": referenced_by,
            "retrieval_reason": retrieval_reason,
        }

    def retrieve(
        self,
        query: str,
        expand_links: bool = True,
        as_of_date: Optional[str] = None,
        topic_numbers: Optional[Iterable[str]] = None,
    ) -> List[Dict]:
        articles: Dict[str, Dict] = {}

        # Stage 1: Exact article & appendix lookup (always consolidated with amendments!)
        for base_id in self._resolve_exact_articles(query):
            art = self._build_article_result(
                base_id,
                score=1.25,
                as_of_date=as_of_date,
                retrieval_reason="exact_article_lookup",
            )
            if art:
                articles[base_id] = art

        for base_id in self._resolve_exact_appendices(query):
            art = self._build_article_result(
                base_id,
                score=1.15,
                as_of_date=as_of_date,
                retrieval_reason="exact_appendix_lookup",
            )
            if art:
                articles[base_id] = art

        if config.EXACT_LOOKUP_SHORT_CIRCUIT and articles and self._is_precise_lookup_query(query):
            if expand_links:
                self._expand_graph_neighbors(articles, as_of_date=as_of_date, query_text=query)
            return sorted(articles.values(), key=lambda x: x["score"], reverse=True)

        # Stage 2: Unified Qdrant Hybrid Search (Dense + Sparse IDF + Payload Filter)
        store, _ = self._ensure_qdrant_and_embedder()
        if store.count() > 0:
            qvec = self._encode_query(query)
            raw_hits = store.hybrid_search(
                query_text=query,
                query_dense_vector=qvec,
                top_k=config.TOP_K_RETRIEVE,
                topic_numbers=topic_numbers,
            )

            # Stage 3: Local ONNX / Torch / Optional Cohere Cross-Encoder Rerank
            reranked = self.reranker.rerank(query, raw_hits, top_n=config.TOP_K_RERANK)

            # Stage 4: Article aggregation + Temporal Amendment Consolidation
            for hit in reranked:
                base_id = self._extract_hit_base_id(hit)

                if base_id not in articles:
                    art = self._build_article_result(
                        base_id,
                        score=float(hit.get("score", 0.0)),
                        as_of_date=as_of_date,
                        retrieval_reason=f"hybrid+{hit.get('reranker', 'rrf')}",
                    )
                    if art:
                        articles[base_id] = art

        # Stage 5: 1-hop LegalPropertyGraph Expansion (CITES, RELATED_TO, GUIDES)
        if expand_links and articles:
            self._expand_graph_neighbors(articles, as_of_date=as_of_date, query_text=query)

        return sorted(articles.values(), key=lambda x: x["score"], reverse=True)

    def _expand_graph_neighbors(
        self,
        articles: Dict[str, Dict],
        as_of_date: Optional[str] = None,
        max_neighbors: int = 4,
        query_text: str = "",
    ) -> None:
        seed_ids = [
            aid for aid, _ in sorted(articles.items(), key=lambda kv: kv[1].get("score", 0.0), reverse=True)
        ][:6]
        neighbors = self.legal_graph.expand_neighbors(
            seed_ids,
            relations={"CITES", "RELATED_TO", "GUIDES"},
            max_neighbors=max(max_neighbors * 6, 24),
        )
        q_tokens = self._query_tokens(query_text) if query_text else set()
        scored_candidates: List[tuple[float, float, str, Dict]] = []
        seen_canonical: set[str] = set(articles.keys())

        for item in neighbors:
            node = item["node"]
            if node.node_type == "amendment_patch":
                continue
            canonical_id = self._canonicalize_node_id(node.node_id)
            if canonical_id in seen_canonical:
                continue
            seen_canonical.add(canonical_id)
            target_node = self.legal_graph.get_node(canonical_id) or node

            overlap = 0.0
            title_overlap = 0.0
            if q_tokens:
                denom = max(1, min(len(q_tokens), 8))
                title_tokens = self._query_tokens(target_node.article_title)
                body_tokens = self._query_tokens(target_node.text[:320])
                if title_tokens:
                    title_overlap = len(q_tokens & title_tokens) / denom
                body_overlap = (len(q_tokens & body_tokens) / denom) if body_tokens else 0.0
                overlap = min(1.0, 0.70 * title_overlap + 0.30 * body_overlap)

            has_amend = bool(self.legal_graph.get_incoming_amendments(canonical_id, as_of_date=as_of_date))
            # Skip low-relevance CITES noise (e.g. "Cho thuê DNTN" cited by a multi-topic decree article) when we already have main hits
            if q_tokens and title_overlap == 0.0 and overlap < 0.15 and item["relation"] == "CITES" and len(articles) >= 3:
                continue
            rank_score = float(item["priority"]) + 0.65 * overlap + (0.08 if has_amend else 0.0)
            scored_candidates.append((rank_score, overlap, canonical_id, item))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        for _, overlap, canonical_id, item in scored_candidates[:max_neighbors]:
            parent = articles.get(item["from_id"])
            parent_score = parent["score"] if parent else 0.5
            parent_label = parent["metadata"].get("article", item["from_id"]) if parent else item["from_id"]
            art = self._build_article_result(
                canonical_id,
                score=parent_score * 0.55 * item["priority"] + 0.45 * overlap,
                as_of_date=as_of_date,
                is_reference=True,
                referenced_by=f"{parent_label} [{item['relation']}]",
                retrieval_reason=f"graph_{item['relation'].lower()}",
            )
            if art:
                articles[canonical_id] = art

    def _is_precise_lookup_query(self, query: str) -> bool:
        normalized = _normalize_text(query)
        has_exact_target = bool(re.search(r"\bdieu\s+\d+[a-z]?\b", normalized))
        if not has_exact_target:
            return False
        broad_intents = ("so sanh", "khac nhau", "doi chieu", "phan tich", "tu van", "duoc khong", "can luu y")
        return not any(intent in normalized for intent in broad_intents)

    def _resolve_exact_articles(self, query: str) -> List[str]:
        normalized = _normalize_text(query)
        match = re.search(r"\bdieu\s+(\d+[a-z]?)\b", normalized)
        if not match:
            return []
        candidates = self.article_number_index.get(match.group(1).lower(), [])
        if not candidates:
            return []

        stopwords = {"dieu", "luat", "nghi", "dinh", "thong", "tu", "quy", "dinh", "cua", "theo", "nam", "hien", "hanh"}
        query_tokens = [
            tok
            for tok in re.findall(r"\d+/\d+/[a-z0-9-]+|\w+", normalized)
            if len(tok) >= 3 and tok not in stopwords and not tok.isdigit()
        ]
        # Require at least one meaningful statute/domain token match so we never false-match unrelated laws
        if not query_tokens:
            return []

        scored = []
        for base_id in candidates:
            doc_text = self.node_doc_text.get(base_id, "")
            # Strong boost for exact statute number match (e.g. 59/2020/qh14, 168/2025/nd-cp)
            score = 0
            for tok in query_tokens:
                if "/" in tok and tok in doc_text:
                    score += 5
                elif tok in doc_text:
                    score += 1
            scored.append((score, base_id))

        scored.sort(reverse=True)
        # Require >= 2 matching content tokens (or a statute number match) to avoid false positives
        if scored and scored[0][0] >= 2:
            best = scored[0][0]
            return [bid for sc, bid in scored if sc == best][:2]
        return []

    def _resolve_exact_appendices(self, query: str) -> List[str]:
        normalized = _normalize_text(query)
        if "phu luc" not in normalized:
            return []
        roman_m = re.search(r"phu luc\s+([ivxlcdm]+)", normalized)
        roman = roman_m.group(1).lower() if roman_m else ""
        query_tokens = [tok for tok in re.findall(r"\w+", normalized) if len(tok) >= 4 and tok not in {"phu", "luc"}]

        scored = []
        for key, base_ids in self.appendix_index.items():
            if roman and f"phu luc {roman}" not in key:
                continue
            for bid in base_ids:
                doc_text = self.node_doc_text.get(bid, "")
                score = sum(1 for tok in query_tokens if tok in doc_text)
                if score > 0:
                    scored.append((score, bid))
        scored.sort(reverse=True)
        return [bid for _, bid in scored[:4]]
