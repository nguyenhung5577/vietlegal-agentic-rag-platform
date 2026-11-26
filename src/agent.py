"""
VietLegal v2.0 — Stateful LangGraph Temporal Agentic GraphRAG.
──────────────────────────────────────────────────────────────
Graph Topology:
  contextualize_and_route
    ├─(out_of_scope)──────────────────────────────────────► END
    └─► retrieve_hybrid_graph
          └─► grade_evidence_crag
                ├─(insufficient & loop < MAX_CRAG_LOOPS)──► retrieve_hybrid_graph
                └─(sufficient)────────────────────────────► synthesize_answer
                                                              └─► verify_citations
                                                                    ├─(failed & retries == 0)─► synthesize_answer
                                                                    └─(passed)────────────────► END
"""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, TypedDict

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

import src.config as config
from src.retriever import _format_results, get_retriever
from src.verifier import CitationTemporalVerifier


# ═══════════════════════════════════════════════════════════
#  1. STATE DEFINITION & OPTIONAL LANGFUSE CALLBACKS
# ═══════════════════════════════════════════════════════════

class LegalAgentState(TypedDict, total=False):
    user_query: str
    standalone_query: str
    chat_history: List[Dict[str, str]]
    as_of_date: Optional[str]
    retrieval_only: bool

    # Routing & planning
    out_of_scope: bool
    out_of_scope_reply: str
    query_type: str
    search_queries: List[str]
    pending_queries: List[str]
    executed_queries: List[str]
    expand_links: bool
    reasoning: str

    # Retrieval & CRAG loop
    retrieved_articles: List[Dict]
    context_text: str
    crag_loop: int
    crag_sufficient: bool
    crag_feedback: str

    # Generation & Deterministic Verification
    answer: str
    verification: Dict
    verify_retries: int
    verifier_feedback: str

    # Telemetry
    trace: List[Dict[str, Any]]
    timings: Dict[str, float]


def _get_langfuse_callbacks() -> List[Any]:
    if not (config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY):
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception:
        return []


# ═══════════════════════════════════════════════════════════
#  2. LLM INITIALIZATION (Groq / Gemini / vLLM OpenAI-Compat)
# ═══════════════════════════════════════════════════════════

_orchestrator_llm: Optional[BaseChatModel] = None
_generator_llm: Optional[BaseChatModel] = None
_verifier = CitationTemporalVerifier()


def get_orchestrator_llm() -> BaseChatModel:
    global _orchestrator_llm
    if _orchestrator_llm is None:
        if config.ORCHESTRATOR_PROVIDER == "google":
            if not config.GOOGLE_ORCHESTRATOR_API_KEY:
                raise RuntimeError("GOOGLE_ORCHESTRATOR_API_KEY is not set.")
            _orchestrator_llm = ChatGoogleGenerativeAI(
                model=config.GOOGLE_ORCHESTRATOR_MODEL,
                google_api_key=config.GOOGLE_ORCHESTRATOR_API_KEY,
                temperature=0,
                timeout=config.ORCHESTRATOR_TIMEOUT_SECONDS,
                max_retries=1,
            )
        elif config.ORCHESTRATOR_PROVIDER == "groq":
            if not config.GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY is not set.")
            _orchestrator_llm = ChatGroq(
                model=config.GROQ_MODEL,
                api_key=config.GROQ_API_KEY,
                temperature=0,
                timeout=config.ORCHESTRATOR_TIMEOUT_SECONDS,
                max_retries=1,
            )
        else:
            raise RuntimeError(f"Unsupported ORCHESTRATOR_PROVIDER: {config.ORCHESTRATOR_PROVIDER}")
    return _orchestrator_llm


def _make_google_generator(model_name: str) -> BaseChatModel:
    kwargs: Dict[str, Any] = {
        "model": model_name,
        "google_api_key": config.GOOGLE_API_KEY,
        "temperature": 0.2,
        "max_output_tokens": 4096,
        "timeout": config.GENERATOR_TIMEOUT_SECONDS,
        "max_retries": config.GENERATOR_MAX_RETRIES,
    }
    if config.GOOGLE_THINKING_BUDGET >= 0:
        kwargs["thinking_budget"] = config.GOOGLE_THINKING_BUDGET
    return ChatGoogleGenerativeAI(**kwargs)


def get_generator_candidates() -> List[tuple[str, BaseChatModel]]:
    """Return ordered (label, llm) candidates for automatic 503/429 resilience."""
    if config.GENERATOR_PROVIDER == "vllm":
        return [(f"vllm:{config.VLLM_MODEL}", get_generator_llm())]

    candidates: List[tuple[str, BaseChatModel]] = []
    if config.GOOGLE_API_KEY:
        seen = set()
        for m in [config.GOOGLE_MODEL, *config.GOOGLE_FALLBACK_MODELS]:
            if m and m not in seen:
                seen.add(m)
                candidates.append((f"google:{m}", _make_google_generator(m)))
    if config.GROQ_API_KEY:
        candidates.append((f"groq:{config.GROQ_MODEL}", ChatGroq(
            model=config.GROQ_MODEL,
            api_key=config.GROQ_API_KEY,
            temperature=0.2,
            timeout=config.GENERATOR_TIMEOUT_SECONDS,
            max_retries=1,
        )))
    return candidates


def get_generator_llm() -> BaseChatModel:
    global _generator_llm
    if _generator_llm is None:
        if config.GENERATOR_PROVIDER == "vllm":
            from langchain_openai import ChatOpenAI

            _generator_llm = ChatOpenAI(
                model=config.VLLM_MODEL,
                base_url=config.VLLM_BASE_URL,
                api_key=config.VLLM_API_KEY,
                temperature=0.2,
                timeout=config.GENERATOR_TIMEOUT_SECONDS,
            )
        else:
            if not config.GOOGLE_API_KEY:
                raise RuntimeError("GOOGLE_API_KEY is not set.")
            _generator_llm = _make_google_generator(config.GOOGLE_MODEL)
    return _generator_llm


# ═══════════════════════════════════════════════════════════
#  3. PROMPTS & TEXT HELPERS
# ═══════════════════════════════════════════════════════════

_ROUTER_SYSTEM = """Bạn là Orchestrator & Temporal Planner trong hệ thống VietLegal-GraphRAG (pháp luật Việt Nam về Tài chính, Ngân hàng, Bảo hiểm, Doanh nghiệp, Đầu tư, Thuế, Kế toán, Thương mại, Lao động).

NHIỆM VỤ:
1. Nếu có lịch sử hội thoại, viết lại câu hỏi hiện tại thành `standalone_query` đầy đủ ngữ cảnh.
2. Nhận diện xem câu hỏi có nằm ngoài phạm vi pháp luật Việt Nam trong miền dữ liệu không (nấu ăn, thời tiết, hình sự, giao thông đường bộ thuần túy không liên quan doanh nghiệp/tài chính -> `out_of_scope: true`).
3. Phân rã thành TỐI ĐA 4 `search_queries` ngắn gọn (5–15 từ khóa pháp lý), tập trung THỰC THỂ + HÀNH VI + SỐ HIỆU/ĐIỀU KHOẢN.
4. Nếu người dùng hỏi về mốc thời gian cụ thể trong quá khứ (VD: "năm 2023", "trước 01/07/2025"), trích xuất `as_of_date` dạng `YYYY-MM-DD`; nếu hỏi quy định hiện hành thì để `null`.

OUTPUT: Chỉ trả về JSON hợp lệ (không markdown):
{"out_of_scope":false,"out_of_scope_reply":"","standalone_query":"...","as_of_date":null,"query_type":"lookup|consultation|comparison","search_queries":["q1","q2"],"expand_links":true,"reasoning":"..."}"""

_CRAG_GRADER_SYSTEM = """Bạn là Evidence Sufficiency Grader (Corrective RAG) cho hệ thống tra cứu pháp luật Việt Nam.
Dựa vào CÂU HỎI và DANH SÁCH TIÊU ĐỀ / TÓM TẮT ĐIỀU LUẬT đã truy xuất được, hãy đánh giá:
- Các điều luật này đã ĐỦ các mảnh ghép pháp lý chính để trả lời chính xác chưa?
- Nếu THIẾU một khía cạnh cụ thể (ví dụ: thiếu Phụ lục danh mục ngành nghề, thiếu Nghị định hướng dẫn/chế tài, thiếu điều khoản về chủ thể thứ hai trong câu hỏi so sánh), trả về `sufficient: false` và đề xuất 1–2 `followup_queries` thật cụ thể (KHÔNG lặp lại các query đã chạy).

OUTPUT: Chỉ trả về JSON hợp lệ (không markdown):
{"sufficient":true,"feedback":"...","followup_queries":[]}"""

_GENERATOR_SYSTEM = """Bạn là CHUYÊN GIA PHÁP LÝ VietLegal-GraphRAG (chuẩn IRAC, ưu tiên độ chính xác tuyệt đối và hiệu lực pháp luật mới nhất).

── QUY TẮC BẮT BUỘC ──
1. CHỈ ĐƯỢC TRÍCH DẪN các Điều, Khoản, Văn bản CÓ THẬT trong phần `VĂN BẢN PHÁP LUẬT TRA CỨU ĐƯỢC`. TUYỆT ĐỐI KHÔNG tự bịa số Điều/Khoản ngoài ngữ cảnh.
2. KIỂM TRA HIỆU LỰC THỜI GIAN & ĐỌC DIFF SỬA ĐỔI (TEMPORAL PRECEDENCE):
   - Nếu một Điều luật có khối `--- [AMENDS] / [REPEALS] / [SUPPLEMENTS] CẬP NHẬT HIỆU LỰC TỪ ... ---`, BẮT BUỘC đối chiếu từng câu chữ giữa bản gốc và bản cập nhật: CHỈ trình bày nội dung đã được sửa đổi/bổ sung, TUYỆT ĐỐI KHÔNG chép lại cụm từ/điều kiện đã bị bãi bỏ ở bản gốc (VD: yêu cầu kiểm toán đã bị lược bỏ), và KHÔNG tự suy diễn nội dung thay đổi không có trong văn bản.
   - Ghi rõ khoản/điểm bị sửa đổi, bãi bỏ kèm đúng số hiệu văn bản sửa đổi có trong ngữ cảnh (không tự mặc định "Điều 1" nếu văn bản sửa đổi không ghi rõ).
3. KIỂM TRA ĐỘ ĐỦ DỮ LIỆU & ĐỊNH DẠNG:
   - Nếu ngữ cảnh thiếu văn bản/phụ lục then chốt, nêu rõ phần kết luận được và phần `!Dữ liệu còn thiếu: [...]`.
   - TUYỆT ĐỐI KHÔNG dùng thẻ HTML như `<br>` hoặc `<br/>` (trong ô bảng Markdown hãy ngăn cách ý bằng dấu `; `).

── CẤU TRÚC TRẢ LỜI ──
- Tra cứu trực tiếp (`lookup`): Trình bày rõ nội dung các Khoản hiện hành + Ghi chú sửa đổi/bãi bỏ (nếu có).
- Tư vấn tình huống (`consultation`): Dùng cấu trúc IRAC gồm:
  ### Phân tích pháp lý (tách rõ từng hành vi / điều kiện)
  ### Kết luận (ĐƯỢC PHÉP / CÓ ĐIỀU KIỆN / KHÔNG ĐƯỢC PHÉP / CẦN TRA CỨU THÊM)
  ### Cơ sở pháp lý (dẫn chiếu ngắn gọn: Khoản — Điều — Số hiệu văn bản)
- So sánh (`comparison`): Bảng đối chiếu trực quan kèm căn cứ điều khoản."""


def _extract_json(raw: str) -> str:
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if fence:
        return fence.group(1).strip()
    brace = re.search(r"\{[\s\S]*\}", raw)
    return brace.group(0) if brace else raw


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def _sanitize_text(text: str) -> str:
    """Remove raw HTML <br> tags cleanly without breaking Markdown table rows."""
    if not text or "<br" not in text.lower():
        return text
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        if line.lstrip().startswith("|"):
            cleaned_lines.append(re.sub(r"\s*<br\s*/?>\s*", "; ", line, flags=re.IGNORECASE))
        else:
            cleaned_lines.append(re.sub(r"<br\s*/?>", "\n", line, flags=re.IGNORECASE))
    return "\n".join(cleaned_lines)


def _normalize_ascii(value: str) -> str:
    value = unicodedata.normalize("NFD", value or "")
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", value.lower()).strip()


def _select_and_format_context(results: List[Dict]) -> tuple[List[Dict], str]:
    if not results:
        return [], ""

    def _sort_key(res: Dict):
        exact = 1 if str(res.get("retrieval_reason", "")).startswith("exact_") else 0
        main = 0 if res.get("is_reference") else 1
        amended = 1 if res.get("amendments") else 0
        return (main, exact, amended, float(res.get("score", 0.0)))

    ranked = sorted(results, key=_sort_key, reverse=True)
    main_res = [r for r in ranked if not r.get("is_reference")]
    ref_res = [r for r in ranked if r.get("is_reference")]

    total_budget = max(1, config.MAX_CONTEXT_ARTICLES)
    ref_budget = max(0, min(config.MAX_REFERENCE_ARTICLES, total_budget))
    main_budget = max(1, total_budget - ref_budget)

    # Preserve balanced representation across sub-queries on multi-part questions
    subquery_indices = sorted({qi for r in main_res for qi in (r.get("matched_queries") or [])})
    selected_main: List[Dict] = []
    seen_main_ids: set[str] = set()
    if len(subquery_indices) >= 2:
        per_facet = max(1, main_budget // len(subquery_indices))
        for qi in subquery_indices:
            picked = 0
            for r in main_res:
                if r["id"] in seen_main_ids:
                    continue
                if qi in (r.get("matched_queries") or []):
                    selected_main.append(r)
                    seen_main_ids.add(r["id"])
                    picked += 1
                    if picked >= per_facet or len(selected_main) >= main_budget:
                        break
    for r in main_res:
        if len(selected_main) >= main_budget:
            break
        if r["id"] not in seen_main_ids:
            selected_main.append(r)
            seen_main_ids.add(r["id"])

    selected = selected_main + ref_res[:ref_budget]
    if len(selected) < total_budget:
        seen_ids = {r["id"] for r in selected}
        for r in ranked:
            if r["id"] not in seen_ids:
                selected.append(r)
                seen_ids.add(r["id"])
            if len(selected) >= total_budget:
                break

    trimmed = []
    for r in selected:
        item = dict(r)
        text = str(r.get("text", ""))
        if config.MAX_ARTICLE_CHARS > 0 and len(text) > config.MAX_ARTICLE_CHARS:
            # Always preserve amendment tail if present
            if "--- [" in text:
                base_part, amend_part = text.split("--- [", 1)
                amend_part = "--- [" + amend_part
                keep_base = max(600, config.MAX_ARTICLE_CHARS - len(amend_part) - 40)
                text = base_part[:keep_base].rstrip() + "\n...[trimmed]\n" + amend_part[:config.MAX_ARTICLE_CHARS]
            else:
                text = text[: config.MAX_ARTICLE_CHARS].rstrip() + "\n...[trimmed]"
        item["text"] = text
        trimmed.append(item)

    blocks = _format_results(trimmed)
    out_blocks = []
    used = 0
    for b in blocks:
        if config.MAX_CONTEXT_CHARS > 0 and used + len(b) > config.MAX_CONTEXT_CHARS and out_blocks:
            break
        out_blocks.append(b)
        used += len(b)
    return trimmed[: len(out_blocks)], "\n".join(out_blocks)


# ═══════════════════════════════════════════════════════════
#  4. LANGGRAPH NODES
# ═══════════════════════════════════════════════════════════

def node_contextualize_and_route(state: LegalAgentState) -> LegalAgentState:
    t0 = time.perf_counter()
    user_query = state["user_query"]
    history = state.get("chat_history") or []
    history_snippet = ""
    if history:
        recent = history[-4:]
        history_snippet = "Lịch sử hội thoại gần nhất:\n" + "\n".join(
            f"- {turn.get('role', 'user')}: {str(turn.get('content', ''))[:300]}" for turn in recent
        ) + "\n\n"

    prompt = f"{history_snippet}Câu hỏi hiện tại: {user_query}"
    callbacks = _get_langfuse_callbacks()
    try:
        resp = get_orchestrator_llm().invoke(
            [SystemMessage(content=_ROUTER_SYSTEM), HumanMessage(content=prompt)],
            config={"callbacks": callbacks} if callbacks else None,
        )
        raw = _message_content_to_text(resp.content).strip()
        plan = json.loads(_extract_json(raw))
    except Exception as exc:
        plan = {
            "out_of_scope": False,
            "standalone_query": user_query,
            "as_of_date": state.get("as_of_date"),
            "query_type": "lookup",
            "search_queries": [user_query],
            "expand_links": True,
            "reasoning": f"Fallback router ({exc})",
        }

    queries = [q for q in plan.get("search_queries", []) if isinstance(q, str) and q.strip()][: config.MAX_SEARCH_QUERIES]
    if not plan.get("out_of_scope") and not queries:
        queries = [plan.get("standalone_query") or user_query]

    dt = time.perf_counter() - t0
    timings = dict(state.get("timings") or {})
    timings["router"] = timings.get("router", 0.0) + dt
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "node": "contextualize_and_route",
            "duration_s": round(dt, 3),
            "query_type": plan.get("query_type", "lookup"),
            "as_of_date": state.get("as_of_date") or plan.get("as_of_date"),
            "queries": queries,
            "out_of_scope": bool(plan.get("out_of_scope", False)),
        }
    )

    return {
        "standalone_query": plan.get("standalone_query") or user_query,
        "as_of_date": state.get("as_of_date") or plan.get("as_of_date"),
        "out_of_scope": bool(plan.get("out_of_scope", False)),
        "out_of_scope_reply": str(
            plan.get("out_of_scope_reply")
            or "Xin lỗi, câu hỏi này nằm ngoài phạm vi pháp luật Việt Nam trong cơ sở dữ liệu hiện tại."
        ),
        "query_type": plan.get("query_type", "lookup"),
        "search_queries": queries,
        "pending_queries": queries,
        "executed_queries": [],
        "expand_links": bool(plan.get("expand_links", True)),
        "reasoning": str(plan.get("reasoning", "")),
        "retrieved_articles": [],
        "crag_loop": 0,
        "verify_retries": 0,
        "trace": trace,
        "timings": timings,
    }


def node_retrieve_hybrid_graph(state: LegalAgentState) -> LegalAgentState:
    t0 = time.perf_counter()
    retriever = get_retriever()
    pending = list(state.get("pending_queries") or [])
    executed = list(state.get("executed_queries") or [])
    existing = {r["id"]: r for r in (state.get("retrieved_articles") or [])}
    as_of_date = state.get("as_of_date")
    expand = state.get("expand_links", True)

    executed.extend(pending)
    batch_results = retriever.retrieve_multi(
        queries=pending,
        standalone_query=state.get("standalone_query") or state["user_query"],
        expand_links=expand,
        as_of_date=as_of_date,
    )
    for res in batch_results:
        aid = res["id"]
        if aid not in existing or res["score"] > existing[aid]["score"]:
            existing[aid] = res

    selected, context_text = _select_and_format_context(list(existing.values()))
    dt = time.perf_counter() - t0
    timings = dict(state.get("timings") or {})
    timings["retriever"] = timings.get("retriever", 0.0) + dt
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "node": "retrieve_hybrid_graph",
            "loop": state.get("crag_loop", 0),
            "duration_s": round(dt, 3),
            "queries_run": pending,
            "articles_found": len(selected),
            "amended_articles": sum(1 for a in selected if a.get("amendments")),
            "reranker_backend": retriever.reranker.backend_name,
        }
    )

    return {
        "pending_queries": [],
        "executed_queries": executed,
        "retrieved_articles": selected,
        "context_text": context_text,
        "trace": trace,
        "timings": timings,
    }


def node_grade_evidence_crag(state: LegalAgentState) -> LegalAgentState:
    t0 = time.perf_counter()
    loop_idx = int(state.get("crag_loop", 0))
    articles = state.get("retrieved_articles") or []

    # Fast-path: skip CRAG LLM call if loop budget reached OR we already have high-confidence coverage of all facets
    num_subqueries = len(state.get("search_queries") or [])
    if num_subqueries >= 2:
        covered_facets = {
            qi
            for a in articles
            if (
                str(a.get("retrieval_reason", "")).startswith("exact_")
                or bool(a.get("amendments"))
                or float(a.get("score", 0.0)) >= 0.35
            )
            for qi in (a.get("matched_queries") or [])
        }
        all_facets_covered = all(qi in covered_facets for qi in range(num_subqueries))
    else:
        all_facets_covered = True

    has_strong_hits = (
        len(articles) >= 3
        and all_facets_covered
        and (
            any(str(a.get("retrieval_reason", "")).startswith("exact_") for a in articles)
            or any(a.get("amendments") for a in articles[:2])
            or float(articles[0].get("score", 0.0)) >= 0.65
        )
    )
    if loop_idx >= config.MAX_CRAG_LOOPS or (state.get("query_type") != "comparison" and has_strong_hits):
        return {"crag_sufficient": True, "crag_feedback": "High-confidence evidence retrieved (fast-path)."}

    digest = "\n".join(
        f"- [{a['metadata'].get('number', '')}] {a['metadata'].get('article', '')} "
        f"(status={a['metadata'].get('temporal_status', 'active')}): {a['text'][:220].replace(chr(10), ' ')}"
        for a in articles[:8]
    ) or "(Không tìm thấy điều luật nào)"

    prompt = (
        f"CÂU HỎI: {state.get('standalone_query') or state['user_query']}\n"
        f"CÁC QUERY ĐÃ CHẠY: {state.get('executed_queries', [])}\n"
        f"ĐIỀU LUẬT ĐÃ TRUY XUẤT:\n{digest}"
    )

    callbacks = _get_langfuse_callbacks()
    sufficient = True
    feedback = "Đủ căn cứ cơ bản."
    followups: List[str] = []
    try:
        resp = get_orchestrator_llm().invoke(
            [SystemMessage(content=_CRAG_GRADER_SYSTEM), HumanMessage(content=prompt)],
            config={"callbacks": callbacks} if callbacks else None,
        )
        parsed = json.loads(_extract_json(_message_content_to_text(resp.content)))
        sufficient = bool(parsed.get("sufficient", True))
        feedback = str(parsed.get("feedback", ""))
        executed_norm = {_normalize_ascii(q) for q in state.get("executed_queries", [])}
        followups = [
            q.strip()
            for q in parsed.get("followup_queries", [])
            if isinstance(q, str) and q.strip() and _normalize_ascii(q) not in executed_norm
        ][:2]
        if not followups:
            sufficient = True
    except Exception as exc:
        feedback = f"CRAG fallback ({exc})"
        sufficient = True

    dt = time.perf_counter() - t0
    timings = dict(state.get("timings") or {})
    timings["crag_grader"] = timings.get("crag_grader", 0.0) + dt
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "node": "grade_evidence_crag",
            "loop": loop_idx,
            "duration_s": round(dt, 3),
            "sufficient": sufficient,
            "followup_queries": followups,
            "feedback": feedback[:160],
        }
    )

    return {
        "crag_sufficient": sufficient,
        "crag_feedback": feedback,
        "pending_queries": followups if not sufficient else [],
        "crag_loop": loop_idx + (0 if sufficient else 1),
        "trace": trace,
        "timings": timings,
    }


def node_synthesize_answer(state: LegalAgentState) -> LegalAgentState:
    if state.get("retrieval_only"):
        return {"answer": ""}

    context = state.get("context_text", "")
    if not context.strip():
        return {"answer": "Không tìm thấy văn bản pháp luật liên quan trong cơ sở dữ liệu hiện tại."}

    t0 = time.perf_counter()
    verifier_note = ""
    if state.get("verifier_feedback"):
        verifier_note = (
            "\n\n[CẢNH BÁO KIỂM CHỨNG — HÃY SỬA LẠI CÂU TRẢ LỜI]:\n"
            f"{state['verifier_feedback']}\n"
            "Chỉ trích dẫn các điều luật có trong ngữ cảnh và nêu rõ sửa đổi/bãi bỏ hiện hành."
        )

    user_prompt = (
        f"CÂU HỎI: {state.get('standalone_query') or state['user_query']}\n"
        f"LOẠI CÂU HỎI: {state.get('query_type', 'lookup')}\n"
        f"MỐC HIỆU LỰC TRA CỨU: {state.get('as_of_date') or 'Hiện hành (mới nhất)'}\n\n"
        f"VĂN BẢN PHÁP LUẬT TRA CỨU ĐƯỢC:\n{context}{verifier_note}"
    )

    callbacks = _get_langfuse_callbacks()
    messages = [SystemMessage(content=_GENERATOR_SYSTEM), HumanMessage(content=user_prompt)]
    answer = ""
    last_exc: Optional[Exception] = None
    for label, llm in get_generator_candidates():
        try:
            resp = llm.invoke(
                messages,
                config={"callbacks": callbacks} if callbacks else None,
            )
            answer = _sanitize_text(_message_content_to_text(resp.content))
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            print(f"Generator {label} failed ({exc}); trying next fallback...")
            continue
    if last_exc is not None:
        raise last_exc

    dt = time.perf_counter() - t0
    timings = dict(state.get("timings") or {})
    timings["generator"] = timings.get("generator", 0.0) + dt
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "node": "synthesize_answer",
            "attempt": int(state.get("verify_retries", 0)) + 1,
            "duration_s": round(dt, 3),
            "answer_chars": len(answer),
        }
    )

    return {"answer": answer, "trace": trace, "timings": timings}


def node_verify_citations(state: LegalAgentState) -> LegalAgentState:
    if not config.ENABLE_CITATION_VERIFIER or state.get("retrieval_only") or not state.get("answer"):
        return {"verification": {"passed": True, "citation_precision": 1.0, "total_citations": 0}}

    t0 = time.perf_counter()
    report = _verifier.verify(state["answer"], state.get("retrieved_articles") or [])
    report_dict = report.to_dict()
    retries = int(state.get("verify_retries", 0))

    feedback_parts = []
    if report.ungrounded_citations:
        feedback_parts.append(f"Phát hiện trích dẫn không có trong ngữ cảnh: {report.ungrounded_citations}")
    if report.temporal_warnings:
        feedback_parts.extend(report.temporal_warnings)

    dt = time.perf_counter() - t0
    timings = dict(state.get("timings") or {})
    timings["verifier"] = timings.get("verifier", 0.0) + dt
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "node": "verify_citations",
            "duration_s": round(dt, 4),
            "passed": report.passed,
            "citation_precision": report_dict["citation_precision"],
            "ungrounded": report.ungrounded_citations,
            "temporal_warnings": report.temporal_warnings,
        }
    )

    return {
        "verification": report_dict,
        "verifier_feedback": "\n".join(feedback_parts),
        "verify_retries": retries + (0 if report.passed else 1),
        "trace": trace,
        "timings": timings,
    }


# ═══════════════════════════════════════════════════════════
#  5. GRAPH COMPILATION (LangGraph with Safe Fallback)
# ═══════════════════════════════════════════════════════════

def _route_after_router(state: LegalAgentState) -> str:
    return "end" if state.get("out_of_scope") else "retrieve"


def _route_after_crag(state: LegalAgentState) -> str:
    if not state.get("crag_sufficient", True) and state.get("pending_queries"):
        return "retrieve"
    return "end" if state.get("retrieval_only") else "synthesize"


def _route_after_verifier(state: LegalAgentState) -> str:
    ver = state.get("verification") or {}
    if not ver.get("passed", True) and int(state.get("verify_retries", 0)) <= 1:
        return "synthesize"
    return "end"


_compiled_graph = None


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is not None:
        return _compiled_graph

    from langgraph.graph import END, StateGraph

    wf = StateGraph(LegalAgentState)
    wf.add_node("contextualize_and_route", node_contextualize_and_route)
    wf.add_node("retrieve_hybrid_graph", node_retrieve_hybrid_graph)
    wf.add_node("grade_evidence_crag", node_grade_evidence_crag)
    wf.add_node("synthesize_answer", node_synthesize_answer)
    wf.add_node("verify_citations", node_verify_citations)

    wf.set_entry_point("contextualize_and_route")
    wf.add_conditional_edges(
        "contextualize_and_route",
        _route_after_router,
        {"end": END, "retrieve": "retrieve_hybrid_graph"},
    )
    wf.add_edge("retrieve_hybrid_graph", "grade_evidence_crag")
    wf.add_conditional_edges(
        "grade_evidence_crag",
        _route_after_crag,
        {"retrieve": "retrieve_hybrid_graph", "synthesize": "synthesize_answer", "end": END},
    )
    wf.add_edge("synthesize_answer", "verify_citations")
    wf.add_conditional_edges(
        "verify_citations",
        _route_after_verifier,
        {"synthesize": "synthesize_answer", "end": END},
    )

    _compiled_graph = wf.compile()
    return _compiled_graph


# ═══════════════════════════════════════════════════════════
#  6. PUBLIC API (Sync + Streaming)
# ═══════════════════════════════════════════════════════════

def run_query_pipeline(
    query: str,
    as_of_date: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    retrieval_only: bool = False,
) -> Dict:
    initial_state: LegalAgentState = {
        "user_query": query,
        "as_of_date": as_of_date,
        "chat_history": chat_history or [],
        "retrieval_only": retrieval_only,
    }
    graph = get_compiled_graph()
    final_state = graph.invoke(initial_state)

    answer = (
        final_state.get("out_of_scope_reply", "")
        if final_state.get("out_of_scope")
        else final_state.get("answer", "")
    )
    return {
        "query": query,
        "standalone_query": final_state.get("standalone_query", query),
        "as_of_date": final_state.get("as_of_date"),
        "plan": {
            "out_of_scope": final_state.get("out_of_scope", False),
            "query_type": final_state.get("query_type", "lookup"),
            "search_queries": final_state.get("executed_queries") or final_state.get("search_queries", []),
            "reasoning": final_state.get("reasoning", ""),
        },
        "retrieved_articles": final_state.get("retrieved_articles", []),
        "context": final_state.get("context_text", ""),
        "answer": answer,
        "verification": final_state.get("verification", {}),
        "trace": final_state.get("trace", []),
        "timings": final_state.get("timings", {}),
    }


def stream_query_pipeline(
    query: str,
    as_of_date: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Iterator[Dict]:
    """Yield structured trace events + streamed answer tokens for Streamlit & FastAPI SSE."""
    retrieval_result = run_query_pipeline(
        query=query,
        as_of_date=as_of_date,
        chat_history=chat_history,
        retrieval_only=True,
    )
    yield {"type": "retrieval_done", "data": retrieval_result}

    if retrieval_result["plan"].get("out_of_scope"):
        yield {"type": "token", "text": retrieval_result["answer"]}
        yield {"type": "done", "verification": {"passed": True, "citation_precision": 1.0, "total_citations": 0}}
        return

    context = retrieval_result.get("context", "")
    if not context.strip():
        yield {"type": "token", "text": "Không tìm thấy văn bản pháp luật liên quan trong cơ sở dữ liệu hiện tại."}
        yield {"type": "done", "verification": {"passed": True, "citation_precision": 1.0, "total_citations": 0}}
        return

    user_prompt = (
        f"CÂU HỎI: {retrieval_result['standalone_query']}\n"
        f"LOẠI CÂU HỎI: {retrieval_result['plan']['query_type']}\n"
        f"MỐC HIỆU LỰC TRA CỨU: {retrieval_result.get('as_of_date') or 'Hiện hành (mới nhất)'}\n\n"
        f"VĂN BẢN PHÁP LUẬT TRA CỨU ĐƯỢC:\n{context}"
    )
    callbacks = _get_langfuse_callbacks()
    full_answer_parts: List[str] = []
    messages = [SystemMessage(content=_GENERATOR_SYSTEM), HumanMessage(content=user_prompt)]
    last_exc: Optional[Exception] = None
    used_model = ""
    t_gen_start = time.perf_counter()

    def _stream_with_first_token_timeout(llm: BaseChatModel, first_token_timeout: float, chunk_timeout: float) -> Iterator[str]:
        """Stream tokens via worker thread so a stalled provider fails over within first_token_timeout seconds."""
        q: queue.Queue = queue.Queue()
        stop_evt = threading.Event()
        sentinel = object()

        def _worker() -> None:
            try:
                for chunk in llm.stream(
                    messages,
                    config={"callbacks": callbacks} if callbacks else None,
                ):
                    if stop_evt.is_set():
                        break
                    txt = _sanitize_text(_message_content_to_text(chunk.content))
                    if txt:
                        q.put(("token", txt))
                q.put(("done", sentinel))
            except Exception as exc:
                q.put(("error", exc))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        got_first = False
        while True:
            wait_s = chunk_timeout if got_first else first_token_timeout
            try:
                kind, payload = q.get(timeout=wait_s)
            except queue.Empty:
                stop_evt.set()
                raise TimeoutError(
                    f"No {'next' if got_first else 'first'} token received within {wait_s:.0f}s"
                )
            if kind == "token":
                got_first = True
                yield payload
            elif kind == "error":
                raise payload
            else:
                break

    candidates = get_generator_candidates()
    first_tok_timeout = float(config.GENERATOR_FIRST_TOKEN_TIMEOUT)
    chunk_timeout = float(max(config.GENERATOR_TIMEOUT_SECONDS, 20))

    for idx, (label, llm) in enumerate(candidates):
        is_last = idx == len(candidates) - 1
        try:
            full_answer_parts.clear()
            for txt in _stream_with_first_token_timeout(
                llm,
                first_token_timeout=(chunk_timeout if is_last else first_tok_timeout),
                chunk_timeout=chunk_timeout,
            ):
                full_answer_parts.append(txt)
                yield {"type": "token", "text": txt}
            used_model = label
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            # Only fallback cleanly if nothing has been streamed yet
            if full_answer_parts:
                raise
            print(f"Generator {label} failed before first token ({exc}); trying next fallback...")
            continue

    if last_exc is not None:
        raise last_exc

    full_answer = _sanitize_text("".join(full_answer_parts))
    report = _verifier.verify(full_answer, retrieval_result.get("retrieved_articles") or []).to_dict()
    yield {
        "type": "done",
        "verification": report,
        "generator_model": used_model,
        "generator_s": round(time.perf_counter() - t_gen_start, 2),
    }


if __name__ == "__main__":
    user_q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Điều 26 Luật Doanh nghiệp hiện hành năm 2025 có sửa đổi hay bãi bỏ khoản nào không?"
    res = run_query_pipeline(user_q)
    print("\n=== ANSWER ===\n", res["answer"])
    print("\n=== VERIFICATION ===\n", json.dumps(res["verification"], ensure_ascii=False, indent=2))
    print("\n=== TRACE ===\n", json.dumps(res["trace"], ensure_ascii=False, indent=2))
