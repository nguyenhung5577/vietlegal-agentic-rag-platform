"""
Qdrant Unified Hybrid Vector Store (Dense MRL + Sparse IDF + Temporal Payload Filters).
───────────────────────────────────────────────────────────────────────────────────────
Supports seamless switching between:
  - Qdrant Local Embedded Mode (QDRANT_PATH=./qdrant_db) — zero external infra for HF Spaces
  - Qdrant Cloud / Server Mode (QDRANT_URL + QDRANT_API_KEY)
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import uuid
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import src.config as config

SPARSE_HASH_SPACE = 2**20  # 1,048,576 deterministic lexical hash buckets


def _normalize_for_sparse(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    return text


def _tokenize_vietnamese_lexical(text: str) -> List[str]:
    """Fast, deterministic Vietnamese unigram + legal-code + bigram tokenizer for Qdrant sparse vectors."""
    norm = _normalize_for_sparse(text)
    # Preserve statutory codes like 76/2025/qh15 or 168/2025/nđ-cp as atomic tokens
    statute_tokens = re.findall(r"\b\d{1,4}/\d{4}/[a-zđ0-9\-]+\b", norm)
    words = re.findall(r"[0-9a-zà-ỹđ]+", norm)
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return statute_tokens + words + bigrams


def text_to_sparse_vector(text: str) -> Tuple[List[int], List[float]]:
    """Convert text into Qdrant-compatible (indices, values) with sublinear TF weighting."""
    tokens = _tokenize_vietnamese_lexical(text)
    if not tokens:
        return [], []
    counts = Counter(tokens)
    bucket_weights: Dict[int, float] = {}
    for tok, cnt in counts.items():
        idx = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) % SPARSE_HASH_SPACE
        weight = 1.0 + math.log(cnt)
        bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight
    indices = sorted(bucket_weights.keys())
    values = [bucket_weights[i] for i in indices]
    return indices, values


def stable_point_id(chunk_id: str) -> str:
    """Map arbitrary string chunk ID to deterministic UUIDv5 for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"vietlegal:{chunk_id}"))


class QdrantHybridStore:
    def __init__(
        self,
        collection_name: Optional[str] = None,
        path: Optional[str] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        from qdrant_client import QdrantClient

        self.collection_name = collection_name or config.QDRANT_COLLECTION
        target_url = url if url is not None else config.QDRANT_URL
        target_api_key = api_key if api_key is not None else config.QDRANT_API_KEY
        target_path = path if path is not None else config.QDRANT_PATH

        if target_url:
            self.client = QdrantClient(url=target_url, api_key=target_api_key or None)
        else:
            self.client = QdrantClient(path=target_path)

    def ensure_collection(self, dense_dim: int, recreate: bool = False) -> None:
        from qdrant_client.models import (
            Distance,
            Modifier,
            ScalarQuantization,
            ScalarQuantizationConfig,
            ScalarType,
            SparseVectorParams,
            VectorParams,
        )

        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(
                        size=dense_dim,
                        distance=Distance.COSINE,
                        quantization_config=ScalarQuantization(
                            scalar=ScalarQuantizationConfig(
                                type=ScalarType.INT8,
                                quantile=0.99,
                                always_ram=True,
                            )
                        ),
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(modifier=Modifier.IDF)
                },
            )

    def upsert_chunks(
        self,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        dense_vectors: Sequence[Sequence[float]],
        metadatas: Sequence[Dict],
        batch_size: int = 128,
    ) -> int:
        from qdrant_client.models import PointStruct, SparseVector

        total = len(chunk_ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            points = []
            for cid, text, dvec, meta in zip(
                chunk_ids[start:end],
                texts[start:end],
                dense_vectors[start:end],
                metadatas[start:end],
            ):
                s_idx, s_val = text_to_sparse_vector(text)
                payload = {
                    **meta,
                    "chunk_id": cid,
                    "text": text,
                }
                points.append(
                    PointStruct(
                        id=stable_point_id(cid),
                        vector={
                            "dense": list(dvec),
                            "sparse": SparseVector(indices=s_idx, values=s_val),
                        },
                        payload=payload,
                    )
                )
            self.client.upsert(collection_name=self.collection_name, points=points)
        return total

    def hybrid_search(
        self,
        query_text: str,
        query_dense_vector: Sequence[float],
        top_k: int = 30,
        topic_numbers: Optional[Iterable[str]] = None,
        doc_numbers: Optional[Iterable[str]] = None,
        chunk_types: Optional[Iterable[str]] = None,
        exclude_statuses: Optional[Iterable[str]] = None,
    ) -> List[Dict]:
        from qdrant_client.models import (
            FieldCondition,
            Filter,
            Fusion,
            FusionQuery,
            MatchAny,
            Prefetch,
            SparseVector,
        )

        must_conditions = []
        must_not_conditions = []

        if topic_numbers:
            must_conditions.append(
                FieldCondition(key="topic_number", match=MatchAny(any=[str(t) for t in topic_numbers]))
            )
        if doc_numbers:
            must_conditions.append(
                FieldCondition(key="number", match=MatchAny(any=list(doc_numbers)))
            )
        if chunk_types:
            must_conditions.append(
                FieldCondition(key="chunk_type", match=MatchAny(any=list(chunk_types)))
            )
        if exclude_statuses:
            must_not_conditions.append(
                FieldCondition(key="status", match=MatchAny(any=list(exclude_statuses)))
            )

        qfilter = (
            Filter(must=must_conditions or None, must_not=must_not_conditions or None)
            if (must_conditions or must_not_conditions)
            else None
        )

        s_idx, s_val = text_to_sparse_vector(query_text)
        prefetch = [
            Prefetch(
                query=list(query_dense_vector),
                using="dense",
                limit=max(top_k * 2, 40),
                filter=qfilter,
            ),
            Prefetch(
                query=SparseVector(indices=s_idx, values=s_val),
                using="sparse",
                limit=max(top_k * 2, 40),
                filter=qfilter,
            ),
        ]

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        hits: List[Dict] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = payload.pop("text", "")
            chunk_id = payload.pop("chunk_id", str(point.id))
            hits.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "metadata": payload,
                    "score": float(point.score or 0.0),
                }
            )
        return hits

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(self.collection_name).count)
