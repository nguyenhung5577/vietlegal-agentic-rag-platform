"""
VietLegal v2.0 Retrieval & Temporal Evaluation Script.
──────────────────────────────────────────────────────
Computes standard IR metrics (Recall@5, Recall@10, MRR@10, NDCG@10) plus
Temporal Amendment Trap accuracy (verifying amending statutes like 76/2025/QH15
are automatically surfaced alongside amended base articles).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retriever import LegalRetriever


def compute_ir_metrics(ranked_ids: List[str], relevant_ids: Set[str]) -> Dict[str, float]:
    if not relevant_ids:
        return {"recall_5": 1.0, "recall_10": 1.0, "mrr_10": 1.0, "ndcg_10": 1.0}

    top5 = ranked_ids[:5]
    top10 = ranked_ids[:10]

    recall_5 = len(set(top5) & relevant_ids) / len(relevant_ids)
    recall_10 = len(set(top10) & relevant_ids) / len(relevant_ids)

    mrr_10 = 0.0
    for rank, aid in enumerate(top10, start=1):
        if aid in relevant_ids:
            mrr_10 = 1.0 / rank
            break

    dcg = sum(1.0 / math.log2(rank + 1) for rank, aid in enumerate(top10, start=1) if aid in relevant_ids)
    ideal_hits = min(len(relevant_ids), 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg_10 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall_5": recall_5,
        "recall_10": recall_10,
        "mrr_10": mrr_10,
        "ndcg_10": ndcg_10,
    }


def evaluate_temporal_traps(trap_path: Path, top_k: int = 5) -> Dict:
    cases = json.loads(trap_path.read_text(encoding="utf-8"))
    retriever = LegalRetriever()

    trap_cases = [c for c in cases if c.get("category") == "temporal_amendment_trap"]
    hits_article = 0
    hits_amendment = 0
    hits_status = 0
    details = []

    for case in trap_cases:
        results = retriever.retrieve(case["query"], expand_links=False)[:top_k]
        found_ids = [r["id"] for r in results]
        expected_ids = set(case.get("expected_article_ids", []))
        expected_amends = set(case.get("expected_amending_docs", []))
        expected_status = case.get("expected_temporal_status", "amended")

        art_hit = bool(set(found_ids) & expected_ids)
        amend_hit = False
        status_hit = False
        for r in results:
            if r["id"] in expected_ids:
                amending_docs = {a.get("source_doc_number", "") for a in r.get("amendments", [])}
                if expected_amends.issubset(amending_docs):
                    amend_hit = True
                if r.get("metadata", {}).get("temporal_status") == expected_status:
                    status_hit = True

        hits_article += int(art_hit)
        hits_amendment += int(amend_hit)
        hits_status += int(status_hit)
        details.append(
            {
                "id": case["id"],
                "article_hit": art_hit,
                "amendment_hit": amend_hit,
                "status_hit": status_hit,
                "top_id": found_ids[0] if found_ids else None,
            }
        )

    n = max(1, len(trap_cases))
    summary = {
        "total_trap_cases": len(trap_cases),
        "article_recall_at_k": round(hits_article / n, 4),
        "amendment_surfaced_rate": round(hits_amendment / n, 4),
        "temporal_status_accuracy": round(hits_status / n, 4),
        "details": details,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2, ensure_ascii=False))
    for d in details:
        flag = "PASS" if (d["article_hit"] and d["amendment_hit"]) else "FAIL"
        print(f"  [{flag}] {d['id']} -> top={d['top_id']} (art={d['article_hit']}, amend={d['amendment_hit']}, status={d['status_hit']})")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VietLegal v2.0 retrieval & temporal accuracy.")
    parser.add_argument("--traps", default="data/eval/temporal_amendment_trap.json")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    evaluate_temporal_traps(ROOT / args.traps, top_k=args.top_k)


if __name__ == "__main__":
    main()
