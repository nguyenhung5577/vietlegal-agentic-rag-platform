"""
VietLegal v2.0 — Streamlit Interactive Demo UI.
───────────────────────────────────────────────
Features:
  - Multi-turn conversational legal chat
  - Optional Temporal Time-Travel (`as_of_date` selector: Hiện hành 2025-2026 vs Trước 01/07/2025)
  - Live LangGraph Execution Trace (Router -> Hybrid+Graph -> CRAG Grader -> Generator -> Verifier)
  - Deterministic Citation & Temporal Verification Badge
  - Interactive Amendment Diff View (Base Statute vs Chronological Amendment/Repeal Patches)
  - 1-Hop Legal Graph Neighborhood Inspector
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import _sanitize_text, stream_query_pipeline
from src.retriever import get_retriever

SAMPLE_QUESTIONS = [
    {
        "tag": "Bãi bỏ & Time-Travel (2025)",
        "question": "Điều 26 Luật Doanh nghiệp quy định trình tự, thủ tục đăng ký doanh nghiệp như thế nào? Có khoản nào bị bãi bỏ theo Luật 76/2025/QH15 không?",
    },
    {
        "tag": "Sửa đổi Tài chính & Ngoại lệ (2025)",
        "question": "Theo Điều 128 Luật Doanh nghiệp sửa đổi 2025, tỷ lệ nợ phải trả trên vốn chủ sở hữu khi phát hành trái phiếu riêng lẻ là bao nhiêu và có ngoại lệ nào không?",
    },
    {
        "tag": "Graph đa tầng AMENDS + CITES",
        "question": "Nhóm cổ đông muốn yêu cầu triệu tập Đại hội đồng cổ đông bất thường theo Luật Doanh nghiệp sửa đổi 2025 phải nộp hồ sơ, chứng cứ gì? Nếu HĐQT không triệu tập thì xử lý thế nào?",
    },
    {
        "tag": "Pháp Điển Ngân hàng (RELATED_TO)",
        "question": "Bảo lãnh, chuyển nhượng, cầm cố, nhờ thu và thanh toán đối với hối phiếu nhận nợ trong lĩnh vực ngân hàng được quy định thế nào và liên quan tới các điều khoản nào?",
    },
]

st.set_page_config(page_title="VietLegal v2.0 — Temporal GraphRAG", layout="wide")


@st.cache_resource(show_spinner="Đang khởi động chỉ mục Qdrant & Legal Graph (chỉ chạy 1 lần)...")
def _warm_retriever():
    r = get_retriever()
    r._ensure_qdrant_and_embedder()
    r.reranker._init_backend()
    return r


_warm_retriever()

st.title("VietLegal v2.0 — Temporal Agentic GraphRAG")
st.caption(
    "LangGraph Corrective RAG · Qdrant Unified Hybrid (Dense+Sparse) · "
    "Legal Amendment Property Graph · Deterministic Citation & Temporal Verifier"
)

if "messages" not in st.session_state:
    st.session_state["messages"] = []

with st.sidebar:
    st.header("Cấu hình Tra cứu")
    temporal_mode = st.radio(
        "Mốc hiệu lực pháp luật (Time-Travel)",
        options=["Hiện hành (Mới nhất 2025–2026)", "Trước 01/07/2025 (2024-12-31)", "Tùy chọn ngày..."],
        index=0,
    )
    as_of_date = None
    if temporal_mode == "Trước 01/07/2025 (2024-12-31)":
        as_of_date = "2024-12-31"
    elif temporal_mode == "Tùy chọn ngày...":
        as_of_date = st.text_input("Ngày hiệu lực (YYYY-MM-DD)", value="2025-07-01").strip() or None

    st.divider()
    st.subheader("Phạm vi Pháp lý (8 Chủ đề + 2025 Overlay)")
    st.markdown(
        """
- **Ngân hàng, Tiền tệ & Tài chính** (Bộ Pháp Điển)
- **Thuế, Phí, Lệ phí & Kế toán, Kiểm toán**
- **Doanh nghiệp, Đầu tư, Thương mại & Bảo hiểm**
- **Lao động**
- **Cập nhật hiệu lực 2025–2026:** Luật DN sửa đổi `76/2025/QH15`, Luật Đầu tư `143/2025/QH15`, NĐ `168/2025/NĐ-CP`
        """.strip()
    )

    if st.button("Xóa lịch sử hội thoại", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.divider()
    st.caption("Demo kỹ thuật AI Engineering — không thay thế tư vấn pháp lý chính thức.")

with st.expander("Câu hỏi mẫu tiêu biểu (kiểm thử hiệu lực 2025 & liên kết Graph)", expanded=len(st.session_state["messages"]) == 0):
    cols = st.columns(2)
    for idx, item in enumerate(SAMPLE_QUESTIONS):
        with cols[idx % 2]:
            with st.container(border=True):
                st.caption(item["tag"])
                st.markdown(item["question"])
                if st.button("Tra cứu câu này", key=f"sample_{idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = item["question"]


def _render_verification_badge(ver: dict) -> None:
    if not ver:
        return
    passed = ver.get("passed", True)
    prec = ver.get("citation_precision", 1.0) * 100
    total = ver.get("total_citations", 0)
    if passed:
        st.success(f"Citation & Temporal Verifier: PASSED · Grounding {prec:.0f}% ({total} trích dẫn đã xác thực)")
    else:
        st.warning(
            f"Verifier Cảnh báo · Grounding {prec:.0f}% · "
            f"Trích dẫn ngoài ngữ cảnh: {ver.get('ungrounded_citations', [])} · "
            f"Cảnh báo hiệu lực: {ver.get('temporal_warnings', [])}"
        )


def _render_evidence_and_diff(articles: list[dict], trace: list[dict]) -> None:
    tab_trace, tab_diff, tab_graph = st.tabs(
        ["LangGraph Trace", "Amendment Diff & Nguồn", "Legal Graph Neighbors"]
    )
    with tab_trace:
        st.json(trace)

    with tab_diff:
        if not articles:
            st.info("Không có điều khoản nào được truy xuất.")
        for idx, art in enumerate(articles, start=1):
            meta = art.get("metadata", {})
            status = meta.get("temporal_status", "active")
            badge = {"active": "[HIỆN HÀNH]", "amended": "[SỬA ĐỔI]", "partially_repealed": "[BÃI BỎ MỘT PHẦN]"}.get(
                status, ""
            )
            title = f"{idx}. {badge} {meta.get('title', '')} ({meta.get('number', '')}) — {meta.get('article', '')}"
            with st.expander(title, expanded=(idx == 1 or bool(art.get("amendments")))):
                amendments = art.get("amendments") or []
                if amendments:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Bản gốc trước sửa đổi**")
                        st.text(art.get("base_text", "")[:2500])
                    with c2:
                        st.markdown("**Bản cập nhật / Sửa đổi / Bãi bỏ**")
                        for am in amendments:
                            st.info(
                                f"**[{am['relation']}] {am['source_doc_number']}** "
                                f"(Hiệu lực: `{am['effective_date']}` | Khoản: `{', '.join(am.get('target_clauses', [])) or 'toàn điều'}`)\n\n"
                                f"{am['patch_text'][:2000]}"
                            )
                else:
                    st.text(art.get("text", "")[:2500])

    with tab_graph:
        if not articles:
            st.info("Không có nút đồ thị.")
        else:
            retriever = get_retriever()
            rows = []
            for art in articles[:5]:
                neighbors = retriever.legal_graph.expand_neighbors([art["id"]], max_neighbors=5)
                for nb in neighbors:
                    rows.append(
                        {
                            "Từ Điều": art["id"],
                            "Quan hệ": nb["relation"],
                            "Chiều": nb["direction"],
                            "Đích": nb["node"].node_id,
                            "Văn bản đích": f"{nb['node'].doc_number} — {nb['node'].article_title[:80]}",
                        }
                    )
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.caption("Không có cạnh đồ thị 1-hop nào cho các điều khoản này.")


# Render previous turns
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            _render_verification_badge(msg["meta"].get("verification", {}))
            _render_evidence_and_diff(
                msg["meta"].get("retrieved_articles", []),
                msg["meta"].get("trace", []),
            )

prompt = st.chat_input("Nhập câu hỏi pháp luật Việt Nam (hỗ trợ hỏi nối tiếp nhiều lượt)...")
if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history_payload = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state["messages"][:-1]
    ]

    with st.chat_message("assistant"):
        t_start = time.perf_counter()
        retrieval_meta = {}
        verification = {}
        placeholder = st.empty()
        acc = []

        with st.spinner("LangGraph Agent đang phân tích, truy xuất Hybrid+Graph và kiểm tra CRAG..."):
            stream_iter = stream_query_pipeline(
                query=prompt,
                as_of_date=as_of_date,
                chat_history=history_payload,
            )
            first_event = next(stream_iter, None)
            if first_event and first_event.get("type") == "retrieval_done":
                retrieval_meta = first_event["data"]

        stream_error = None
        try:
            for event in stream_iter:
                if event.get("type") == "token":
                    acc.append(event["text"])
                    placeholder.markdown(_sanitize_text("".join(acc)) + "▌")
                elif event.get("type") == "done":
                    verification = event.get("verification", {})
        except Exception as exc:
            stream_error = str(exc)

        final_answer = _sanitize_text("".join(acc))
        placeholder.markdown(final_answer)
        if stream_error:
            st.warning(
                f"Kết nối LLM bị gián đoạn giữa chừng ({stream_error}). "
                "Phần nội dung phía trên đã được giữ lại — bạn có thể bấm gửi lại để hoàn tất."
            )
        total_s = time.perf_counter() - t_start

        timings = retrieval_meta.get("timings", {})
        mcols = st.columns(4)
        mcols[0].metric("Router", f"{timings.get('router', 0):.2f}s")
        mcols[1].metric("Hybrid+Graph", f"{timings.get('retriever', 0):.2f}s")
        mcols[2].metric("CRAG Grader", f"{timings.get('crag_grader', 0):.2f}s")
        mcols[3].metric("Total", f"{total_s:.2f}s")

        _render_verification_badge(verification)
        _render_evidence_and_diff(
            retrieval_meta.get("retrieved_articles", []),
            retrieval_meta.get("trace", []),
        )

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": final_answer,
                "meta": {
                    "verification": verification,
                    "retrieved_articles": retrieval_meta.get("retrieved_articles", []),
                    "trace": retrieval_meta.get("trace", []),
                },
            }
        )
