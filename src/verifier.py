"""
Deterministic Citation & Temporal Validity Verifier.
────────────────────────────────────────────────────
Zero-latency post-generation guardrail used by:
  1. LangGraph Verifier Node (detects ungrounded citations or repealed-clause blindness
     and triggers a single targeted regeneration pass when needed).
  2. Evaluation pipeline (computes deterministic Citation Grounding Rate & Hallucination Rate).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", text.lower()).strip()


_CITATION_RE = re.compile(
    r"(?:(?:điểm\s+[a-zđ0-9]+\s+)?(?:khoản\s+\d+[a-z]?\s+)?)?"
    r"Điều\s+(\d+[a-z]?)(?!\.\d)"
    r"(?:\s*,?\s*(?:của\s+)?((?:Luật|Nghị định|Thông tư|Quyết định|Văn bản)\s+[^.;()\n]{2,65}?))?"
    r"(?=[,.;:()\n]|$|\s+(?:và|hoặc|tại|theo|được|có|quy))",
    re.IGNORECASE,
)

_DOC_NUM_RE = re.compile(r"\b(\d{1,4}/\d{4}/[A-ZĐ0-9\-]+)\b", re.IGNORECASE)


@dataclass
class VerificationReport:
    passed: bool
    citation_precision: float
    total_citations: int
    grounded_citations: List[str] = field(default_factory=list)
    ungrounded_citations: List[str] = field(default_factory=list)
    temporal_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "passed": self.passed,
            "citation_precision": round(self.citation_precision, 4),
            "total_citations": self.total_citations,
            "grounded_citations": self.grounded_citations,
            "ungrounded_citations": self.ungrounded_citations,
            "temporal_warnings": self.temporal_warnings,
        }


class CitationTemporalVerifier:
    """Verify every statutory citation in an LLM answer against retrieved evidence."""

    def verify(self, answer: str, retrieved_articles: List[Dict]) -> VerificationReport:
        if not answer or not answer.strip():
            return VerificationReport(passed=True, citation_precision=1.0, total_citations=0)

        # Build lookup sets from retrieved evidence
        allowed_articles: Set[str] = set()
        allowed_pairs: Set[Tuple[str, str]] = set()
        allowed_doc_nums: Set[str] = set()
        context_blob_norm = ""

        amended_articles: List[Dict] = []

        for item in retrieved_articles:
            meta = item.get("metadata", {}) or {}
            art_title = str(meta.get("article", ""))
            art_num = str(meta.get("article_number") or "")
            # Handle PhapDien codified titles like "Điều 22.2.LQ.57" or "Điều 22.2.TT.1.7" -> extract trailing "57" / "7"
            pd_match = re.search(r"Điều\s+\d+\.\d+\.[A-ZĐ]+(?:\.\d+)*\.(\d+[a-z]?)\b", art_title, re.IGNORECASE)
            if pd_match:
                art_num = pd_match.group(1)
            elif not art_num:
                m = re.search(r"Điều\s+(\d+[a-z]?)\b", art_title, re.IGNORECASE)
                art_num = m.group(1) if m else ""
            doc_num = _norm(str(meta.get("number", "")))

            if art_num:
                allowed_articles.add(art_num.lower())
                if doc_num:
                    allowed_pairs.add((art_num.lower(), doc_num))
            if doc_num:
                allowed_doc_nums.add(doc_num)

            text = str(item.get("text", ""))
            # Collect statutory article numbers referenced inside retrieved text (including PhapDien codified IDs)
            for inner_pd in re.finditer(r"Điều\s+\d+\.\d+\.[A-ZĐ]+(?:\.\d+)*\.(\d+[a-z]?)\b", text, re.IGNORECASE):
                allowed_articles.add(inner_pd.group(1).lower())
            for inner_m in re.finditer(r"Điều\s+(\d+[a-z]?)(?!\.\d)", text, re.IGNORECASE):
                allowed_articles.add(inner_m.group(1).lower())

            context_blob_norm += " " + _norm(text[:4000]) + " " + _norm(str(meta.get("article", "")))

            if meta.get("temporal_status") in {"amended", "partially_repealed", "superseded"} or item.get("amendments"):
                amended_articles.append(item)
                for am in item.get("amendments") or []:
                    src_doc = _norm(str(am.get("source_doc_number", "")))
                    if src_doc:
                        allowed_doc_nums.add(src_doc)
                        # Amending statutes place amendment clauses in Điều 1 and effective date in Điều 2/3
                        for amend_art in ("1", "2", "3"):
                            allowed_articles.add(amend_art)
                            allowed_pairs.add((amend_art, src_doc))

        # Strip markdown emphasis so citations like 'Luật số 76/2025/QH15**' parse cleanly
        clean_answer = re.sub(r"[*_`]+", "", answer)

        # Extract citations from answer
        grounded: List[str] = []
        ungrounded: List[str] = []
        seen_spans: Set[str] = set()

        for match in _CITATION_RE.finditer(clean_answer):
            raw_span = match.group(0).strip()
            art_num = match.group(1).lower()
            doc_tail = (match.group(2) or "").strip()
            key = f"{art_num}|{doc_tail.lower()}"
            if key in seen_spans:
                continue
            seen_spans.add(key)

            doc_num_match = _DOC_NUM_RE.search(doc_tail)
            cited_doc_num = _norm(doc_num_match.group(1)) if doc_num_match else ""

            if cited_doc_num:
                is_grounded = (
                    (art_num, cited_doc_num) in allowed_pairs
                    or (art_num in allowed_articles and cited_doc_num in allowed_doc_nums)
                    or (cited_doc_num in context_blob_norm and art_num in allowed_articles)
                )
            else:
                is_grounded = art_num in allowed_articles

            if is_grounded:
                grounded.append(raw_span)
            else:
                ungrounded.append(raw_span)

        # Temporal safety check: if retrieved context includes an amended/partially_repealed article
        # and the answer cites that article, ensure the answer acknowledges the amending statute/update.
        answer_norm = _norm(answer)
        temporal_warnings: List[str] = []
        for item in amended_articles:
            meta = item.get("metadata", {}) or {}
            art_num = str(meta.get("article_number") or "")
            if art_num and re.search(rf"\bdieu\s+{re.escape(art_num.lower())}\b", answer_norm):
                amendments = item.get("amendments", [])
                amended_by = [str(a.get("source_doc_number", "")) for a in amendments] or list(meta.get("amended_by", []))
                acknowledged = any(
                    _norm(src) in answer_norm or "sua doi" in answer_norm or "bai bo" in answer_norm or "2025" in answer_norm
                    for src in amended_by
                    if src
                )
                if amended_by and not acknowledged:
                    temporal_warnings.append(
                        f"Điều {art_num} ({meta.get('number', '')}) đã được sửa đổi/bãi bỏ bởi {', '.join(amended_by)} "
                        f"nhưng câu trả lời chưa nêu rõ cập nhật hiệu lực mới nhất."
                    )

        total = len(grounded) + len(ungrounded)
        precision = (len(grounded) / total) if total > 0 else 1.0
        passed = (len(ungrounded) == 0) and (len(temporal_warnings) == 0)

        return VerificationReport(
            passed=passed,
            citation_precision=precision,
            total_citations=total,
            grounded_citations=grounded,
            ungrounded_citations=ungrounded,
            temporal_warnings=temporal_warnings,
        )
