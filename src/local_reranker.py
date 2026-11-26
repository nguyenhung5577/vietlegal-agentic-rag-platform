"""
Unified Cross-Encoder Reranker (GPU Fine-Tuned Local / Pre-Exported ONNX / Fast Cohere API on CPU).
───────────────────────────────────────────────────────────────────────────────────────────────────
Hardware-aware selection in `auto` mode:
  1. CUDA GPU available + LOCAL_RERANKER_MODEL -> PyTorch fine-tuned CrossEncoder (42ms/20 docs).
  2. CPU-only (e.g. 2-vCPU HF Spaces) + COHERE_API_KEY -> Cohere Rerank API (~0.3s, zero CPU stall).
  3. CPU-only without Cohere -> Pre-exported ONNX (if available, NEVER slow JIT export on CPU)
     or hybrid RRF pass-through (already fine-tuned MRL-512d Hybrid with 0.91 Recall@10!).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import src.config as config


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class LocalONNXReranker:
    """CPU-optimized ONNX Runtime Cross-Encoder reranker (requires pre-exported .onnx files)."""

    def __init__(self, model_name_or_path: str, max_length: int = 256) -> None:
        from pathlib import Path
        from huggingface_hub import list_repo_files
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer

        local_dir = Path(model_name_or_path)
        if local_dir.exists():
            has_onnx = any(local_dir.glob("*.onnx")) or any((local_dir / "onnx").glob("*.onnx"))
        else:
            files = list_repo_files(model_name_or_path)
            has_onnx = any(f.endswith(".onnx") for f in files)
        if not has_onnx:
            raise FileNotFoundError(
                f"No pre-exported .onnx file found in {model_name_or_path}; skipping slow runtime JIT export."
            )

        self.model_name = model_name_or_path
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = ORTModelForSequenceClassification.from_pretrained(model_name_or_path, export=False)

    def score_pairs(self, query: str, documents: Sequence[str], batch_size: int = 8) -> List[float]:
        scores: List[float] = []
        for start in range(0, len(documents), batch_size):
            batch_docs = list(documents[start : start + batch_size])
            inputs = self.tokenizer(
                [query] * len(batch_docs),
                batch_docs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            outputs = self.model(**inputs)
            logits = outputs.logits
            for row in logits:
                val = float(row[0]) if len(row) == 1 else float(row[-1])
                scores.append(_sigmoid(val))
        return scores


class TorchCrossEncoderReranker:
    """PyTorch CrossEncoder reranker (42ms on GPU; optionally usable on CPU when explicitly requested)."""

    def __init__(self, model_name_or_path: str, max_length: int = 256, device: Optional[str] = None) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name_or_path, max_length=max_length, device=target_device)

    def score_pairs(self, query: str, documents: Sequence[str], batch_size: int = 16) -> List[float]:
        pairs = [(query, doc) for doc in documents]
        raw_scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return [_sigmoid(float(s)) for s in raw_scores]


class RerankerService:
    """Hardware-aware reranker facade avoiding multi-minute CPU stalls on HF Spaces."""

    def __init__(self) -> None:
        self.backend_name = "none"
        self._onnx: Optional[LocalONNXReranker] = None
        self._torch: Optional[TorchCrossEncoderReranker] = None
        self._cohere = None
        self._initialized = False

    def _has_cuda(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _init_backend(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        requested = config.RERANKER_BACKEND
        has_cuda = self._has_cuda()

        if requested == "none":
            self.backend_name = "hybrid_rrf_only"
            return

        # Explicit ONNX mode
        if requested == "onnx" and config.LOCAL_RERANKER_MODEL:
            try:
                self._onnx = LocalONNXReranker(config.LOCAL_RERANKER_MODEL, max_length=config.RERANK_MAX_LENGTH)
                self.backend_name = f"onnx:{config.LOCAL_RERANKER_MODEL}"
                return
            except Exception as exc:
                print(f"Pre-exported ONNX reranker unavailable ({exc}); checking fallback...")

        # GPU or explicit Torch mode -> fast fine-tuned local CrossEncoder (42ms on GPU!)
        if (requested == "torch" or (requested == "auto" and has_cuda)) and config.LOCAL_RERANKER_MODEL:
            try:
                self._torch = TorchCrossEncoderReranker(
                    config.LOCAL_RERANKER_MODEL,
                    max_length=config.RERANK_MAX_LENGTH,
                )
                self.backend_name = f"torch:{config.LOCAL_RERANKER_MODEL}"
                return
            except Exception as exc:
                print(f"Torch CrossEncoder unavailable ({exc}); checking fallback...")

        # CPU-only auto mode: prefer fast Cohere API (~0.3s) if key is available
        if requested in {"auto", "cohere"} and config.COHERE_API_KEY:
            try:
                import cohere

                self._cohere = cohere.ClientV2(api_key=config.COHERE_API_KEY)
                self.backend_name = f"cohere:{config.COHERE_RERANK_MODEL}"
                return
            except Exception as exc:
                print(f"Cohere reranker unavailable ({exc}); checking pre-exported ONNX...")

        # CPU auto fallback: try pre-exported ONNX only (never slow JIT export)
        if requested == "auto" and config.LOCAL_RERANKER_MODEL:
            try:
                self._onnx = LocalONNXReranker(config.LOCAL_RERANKER_MODEL, max_length=config.RERANK_MAX_LENGTH)
                self.backend_name = f"onnx:{config.LOCAL_RERANKER_MODEL}"
                return
            except Exception:
                pass

        # Fast CPU safe default: fine-tuned MRL-512d Hybrid RRF (0.91 Recall@10, <2s total!)
        self.backend_name = "hybrid_rrf_only"

    def rerank(self, query: str, candidates: List[Dict], top_n: int = 10) -> List[Dict]:
        if not candidates:
            return []
        self._init_backend()

        pool = candidates[: config.RERANK_POOL_SIZE]
        docs = [str(c.get("text", ""))[:1000] for c in pool]

        if self._torch is not None:
            scores = self._torch.score_pairs(query, docs)
            scored = [{**c, "score": s, "reranker": self.backend_name} for c, s in zip(pool, scores)]
            return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_n]

        if self._cohere is not None:
            try:
                resp = self._cohere.rerank(
                    model=config.COHERE_RERANK_MODEL,
                    query=query,
                    documents=docs,
                    top_n=min(top_n, len(docs)),
                )
                return [
                    {**pool[r.index], "score": float(r.relevance_score), "reranker": self.backend_name}
                    for r in resp.results
                ]
            except Exception as exc:
                print(f"Cohere rerank error ({exc}); falling back to hybrid RRF scores.")

        if self._onnx is not None:
            scores = self._onnx.score_pairs(query, docs)
            scored = [{**c, "score": s, "reranker": self.backend_name} for c, s in zip(pool, scores)]
            return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_n]

        return sorted(candidates, key=lambda x: x.get("score", 0.0), reverse=True)[:top_n]
