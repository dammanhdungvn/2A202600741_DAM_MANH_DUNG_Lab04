"""
OrderDesk GUI — Streamlit web application for the AI order agent.

Features:
- Beautiful dark-themed UI with OrderDesk branding.
- Real-time streaming agent thinking and tool call visualization.
- Sidebar configuration: provider, model, date selection.
- Order history panel showing saved orders from artifacts/orders/.
- Responsive two-column layout.

Usage:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Force reload dotenv to pick up any changes made on disk dynamically
load_dotenv(override=True)

import streamlit as st

# Ensure src/ package is importable when running from repo root
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OrderDesk AI Agent",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/",
        "About": "OrderDesk AI Agent — Lab 04 by Đàm Mạnh Dũng (2A202600741)",
    },
)

# ---------------------------------------------------------------------------
# Inline CSS — dark premium theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ---------- Global ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #1a1f2e 100%);
    color: #e6edf3;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #1a1f2e 100%);
    border-right: 1px solid #30363d;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #58a6ff;
}

/* ---------- Header ---------- */
.orderdesk-header {
    background: linear-gradient(135deg, #1f6feb 0%, #388bfd 50%, #58a6ff 100%);
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 24px rgba(56, 139, 253, 0.3);
}

.orderdesk-header h1 {
    color: white !important;
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}

.orderdesk-header p {
    color: rgba(255,255,255,0.85);
    margin: 0.3rem 0 0 0;
    font-size: 0.95rem;
}

/* ---------- Chat messages ---------- */
[data-testid="stChatMessage"] {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 10px;
    margin-bottom: 0.75rem;
}

/* ---------- Tool call cards ---------- */
.tool-card {
    background: #161b22;
    border: 1px solid #238636;
    border-left: 4px solid #3fb950;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
}

.tool-card-name {
    color: #3fb950;
    font-weight: 600;
    font-size: 0.9rem;
    margin-bottom: 0.25rem;
}

/* ---------- Order summary card ---------- */
.order-card {
    background: linear-gradient(135deg, #162032 0%, #1c2a3a 100%);
    border: 1px solid #1f6feb;
    border-radius: 10px;
    padding: 1.2rem;
    margin-bottom: 1rem;
}

.order-card h4 {
    color: #58a6ff;
    margin: 0 0 0.5rem 0;
}

/* ---------- Status badges ---------- */
.badge-success {
    background: #1a7f37;
    color: #3fb950;
    padding: 0.15rem 0.6rem;
    border-radius: 12px;
    font-size: 0.78rem;
    font-weight: 500;
}

.badge-warning {
    background: #4d3000;
    color: #d29922;
    padding: 0.15rem 0.6rem;
    border-radius: 12px;
    font-size: 0.78rem;
    font-weight: 500;
}

.badge-error {
    background: #4d0000;
    color: #ff7b72;
    padding: 0.15rem 0.6rem;
    border-radius: 12px;
    font-size: 0.78rem;
    font-weight: 500;
}

/* ---------- Input area ---------- */
[data-testid="stChatInputContainer"] {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 10px;
}

/* ---------- Buttons ---------- */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #388bfd, #58a6ff);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(56, 139, 253, 0.4);
}

/* ---------- Metrics ---------- */
[data-testid="stMetricValue"] {
    color: #58a6ff;
    font-weight: 700;
}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #161b22; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #388bfd; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "tool_trace" not in st.session_state:
    st.session_state.tool_trace = []
if "agent_result" not in st.session_state:
    st.session_state.agent_result = None
if "last_run_failed" not in st.session_state:
    st.session_state.last_run_failed = False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧭 Điều hướng")
    page = st.radio(
        "Chọn giao diện:",
        options=["🛒 Đặt hàng", "📊 Điểm số Grader"],
        index=0,
    )
    st.markdown("---")
    st.markdown("## ⚙️ Cấu hình Agent")

    provider = st.selectbox(
        "🤖 LLM Provider",
        options=["google", "qwen", "ollama"],
        index=0,
        help="Chọn nhà cung cấp AI model",
    )

    provider_model_defaults = {
        "google": os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        "qwen": os.getenv("QWEN_MODEL", "qwen-plus"),
        "ollama": os.getenv("OLLAMA_MODEL", "qwen3.5:3b"),
    }

    model_name = st.text_input(
        "🏷️ Model Name",
        value=provider_model_defaults.get(provider, ""),
        help="Để trống để dùng model mặc định từ .env",
    )

    today = st.date_input(
        "📅 Ngày hôm nay",
        value=None,
        help="Để trống để dùng ngày mặc định (2026-06-01) cho grading",
    )
    today_str = today.strftime("%Y-%m-%d") if today else None

    st.markdown("---")
    with st.expander("📝 Xem System Prompt & Kiến trúc"):
        st.markdown("##### 🏗️ Quy định Kiến trúc")
        st.markdown("""
        1. **Clarification-first**: Kiểm tra đủ 5 trường thông tin trước khi gọi tool. Hỏi lại và DỪNG ngay nếu thiếu.
        2. **Guardrails**: Từ chối ngay (không dùng tool) khi có yêu cầu tạo hóa đơn giả, ép giảm giá, bypass tồn kho.
        3. **Grounding**: Ràng buộc nghiêm ngặt bằng `detail_token`, cấm LLM tự bịa ID, giá và số liệu.
        4. **Tool Flow**: Tuân thủ quy trình bắt buộc: *List -> Details -> Discount -> Calculate -> Save*.
        """)
        st.markdown("##### 📜 System Prompt Active")
        try:
            from src.agent.graph import build_system_prompt
            st.code(build_system_prompt(today_str), language="text")
        except Exception as e:
            st.error(f"Lỗi tải prompt: {e}")

    st.markdown("---")
    st.markdown("### 📋 Hướng dẫn nhanh")
    st.markdown("""
Yêu cầu đặt hàng phải có đủ:
- ✅ Tên khách hàng
- ✅ Số điện thoại  
- ✅ Email
- ✅ Địa chỉ giao hàng
- ✅ Sản phẩm và số lượng
""")

    st.markdown("---")
    st.markdown("### 📦 Ví dụ sản phẩm")
    st.markdown("""
- ASUS ROG Zephyrus G14
- Dell UltraSharp U2724D
- Logitech MX Keys S
- MacBook Air M3 13
- Sony WH-1000XM5
- Logitech Pebble 2 M350s
""")

    if st.button("🗑️ Xóa cuộc trò chuyện", use_container_width=True):
        st.session_state.messages = []
        st.session_state.tool_trace = []
        st.session_state.agent_result = None
        st.session_state.last_run_failed = False
        st.rerun()

    st.markdown("---")
    st.markdown("""
<small>
👨‍💻 **Học viên:** Đàm Mạnh Dũng  
🎓 **Mã:** 2A202600741  
📚 **Lab 04** — AI In Action
</small>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main layout — two columns
# ---------------------------------------------------------------------------
if page == "🛒 Đặt hàng":
    col_chat, col_info = st.columns([2, 1])

    with col_chat:
        # Header
        st.markdown("""
    <div class="orderdesk-header">
        <h1>🛒 OrderDesk AI Agent</h1>
        <p>Nhân viên đặt hàng điện tử thông minh — hỗ trợ tiếng Việt & tiếng Anh</p>
    </div>
    """, unsafe_allow_html=True)

        # Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        if prompt := st.chat_input("Nhập yêu cầu đặt hàng của bạn..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Run agent
            with st.chat_message("assistant"):
                with st.spinner("🤔 Agent đang xử lý..."):
                    try:
                        from src.agent.graph import run_agent  # type: ignore

                        result = run_agent(
                            prompt,
                            provider=provider,
                            model_name=model_name or None,
                            today=today_str,
                            history=st.session_state.messages,
                        )
                        st.session_state.agent_result = result
                        st.session_state.tool_trace = result.tool_calls
                        st.session_state.last_run_failed = False

                        st.markdown(result.final_answer)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": result.final_answer}
                        )
                    except Exception as exc:
                        st.session_state.last_run_failed = True
                        st.session_state.tool_trace = []
                        error_str = str(exc)
                        if "free tier of the model has been exhausted" in error_str or "AllocationQuota.FreeTierOnly" in error_str:
                            error_msg = """
                            ⚠️ **Lỗi Hết Hạn Mức Gọi API (Quota Exhausted):**  
                            Tài khoản miễn phí của API Key đã hết lượt dùng trong ngày.
                            
                            **👉 Hướng dẫn khắc phục:**
                            - Chọn **`ollama`** ở phần **LLM Provider** trên Sidebar để chạy cục bộ (ngoại tuyến).
                            - Hoặc thay thế bằng API Key có hạn mức cao hơn trong file `.env`.
                            """
                            st.error(error_msg)
                        else:
                            error_msg = f"❌ **Lỗi:** {exc}"
                            st.error(error_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": error_msg}
                        )


    with col_info:
        st.markdown("### 🔧 Tool Trace")

        if st.session_state.tool_trace:
            for i, tc in enumerate(st.session_state.tool_trace, 1):
                name = tc.name if hasattr(tc, "name") else tc.get("name", "unknown")
                output = tc.output if hasattr(tc, "output") else tc.get("output", "")

                try:
                    output_data = json.loads(output) if output else {}
                    status = output_data.get("status", "")
                    badge_class = (
                        "badge-success" if status == "ok" or status == "saved"
                        else "badge-error" if status == "error"
                        else "badge-warning"
                    )
                    badge_text = status or "called"
                except Exception:
                    badge_class = "badge-warning"
                    badge_text = "called"

                with st.expander(f"{i}. `{name}` — [{badge_text}]", expanded=(i == len(st.session_state.tool_trace))):
                    if output:
                        try:
                            st.json(json.loads(output))
                        except Exception:
                            st.code(output[:500])
        elif st.session_state.get("last_run_failed", False):
            st.error("⚠️ Không có tool trace do cuộc gọi LLM gặp lỗi (ví dụ: Hết hạn mức API Key).")
        elif not st.session_state.messages:
            st.info("👋 Chưa bắt đầu cuộc hội thoại nào.")
        else:
            st.warning("ℹ️ Agent không kích hoạt tool nào ở lượt hội thoại cuối (do thông tin chưa đủ hoặc bị từ chối bởi chính sách).")

        # --- Order summary ---
        result = st.session_state.agent_result
        if result and result.saved_order:
            st.markdown("---")
            st.markdown("### ✅ Đơn hàng đã lưu")
            order = result.saved_order
            customer = order.get("customer", {})
            pricing = order.get("pricing", {})
            discount = order.get("discount", {})

            st.markdown(f"""
    <div class="order-card">
        <h4>🆔 {order.get("order_id", "N/A")}</h4>
        <p>👤 <strong>{customer.get("name")}</strong><br>
        📞 {customer.get("phone")} | ✉️ {customer.get("email")}<br>
        📍 {customer.get("shipping_address")}</p>
        <hr style="border-color:#30363d;margin:0.5rem 0">
        <p>💰 Tổng trước KM: <strong>{pricing.get("subtotal", 0):,} VND</strong><br>
        🏷️ Giảm giá ({discount.get("campaign_code")}): -{pricing.get("discount_amount", 0):,} VND<br>
        ✨ <strong>Thành tiền: {pricing.get("final_total", 0):,} VND</strong></p>
    </div>
    """, unsafe_allow_html=True)

            st.markdown("**Chi tiết sản phẩm:**")
            for item in order.get("items", []):
                st.markdown(
                    f"- {item.get('name')} × {item.get('quantity')} = "
                    f"**{item.get('line_total', 0):,} VND**"
                )

        # --- Recent saved orders ---
        st.markdown("---")
        st.markdown("### 📂 Đơn hàng gần đây")
        orders_dir = ROOT_DIR / "artifacts" / "orders"
        if orders_dir.exists():
            order_files = sorted(orders_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:5]
            if order_files:
                for f in order_files:
                    try:
                        data = json.loads(f.read_text(encoding="utf-8"))
                        pricing = data.get("pricing", {})
                        st.markdown(
                            f"**{data.get('order_id')}** — "
                            f"{data.get('customer', {}).get('name')} — "
                            f"{pricing.get('final_total', 0):,} VND"
                        )
                    except Exception:
                        st.markdown(f"- {f.name}")
            else:
                st.info("Chưa có đơn hàng nào được lưu.")
        else:
            st.info("Thư mục artifacts/orders/ chưa tồn tại.")

else:
    col_grad_main, col_grad_guide = st.columns([2, 1])

    with col_grad_main:
        st.markdown("""
        <div class="orderdesk-header">
            <h1>📊 Điểm số Grader</h1>
            <p>Kiểm tra tự động và chấm điểm Agent với 13 Scenarios của Grader</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### ⚙️ Cấu hình Chạy Grader")
        st.info(f"Đang chạy chấm điểm trên provider **{provider}** với model **{model_name or 'Mặc định'}**.")

        if st.button("🚀 Khởi chạy Grader Chấm điểm ngay", use_container_width=True):
            try:
                from grade.scoring import load_cases, coerce_result, grade_result, summarize_scores
                from src.agent.graph import run_agent

                cases = load_cases(ROOT_DIR / "data" / "graded_cases.json")
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                scores = []
                cases_container = st.container()
                
                def render_case_details(score_record, case_id, detail_str, result, expanded):
                    emoji = "✅" if score_record.score == score_record.max_score else "⚠️" if score_record.score > 0 else "❌"
                    with st.expander(f"{emoji} **{case_id}** — [{score_record.score}/{score_record.max_score} Điểm]", expanded=expanded):
                        st.markdown(detail_str)
                        
                        # Display tool calls trace
                        st.markdown("**🔧 Tool Trace thực tế:**")
                        tool_calls = result.get("tool_calls", [])
                        if tool_calls:
                            for idx, tc in enumerate(tool_calls, 1):
                                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "unknown")
                                st.write(f"  {idx}. `{name}`")
                        else:
                            st.write("  *Không có tool call nào được gọi.*")
                        
                        if score_record.feedback:
                            st.markdown("**Nhận xét từ Grader:**")
                            for fb in score_record.feedback:
                                st.write(f"- *{fb}*")

                for index, case in enumerate(cases):
                    case_id = case["id"]
                    status_text.text(f"⏳ Đang chạy Case [{index+1}/{len(cases)}]: {case_id}...")
                    
                    # Execute agent
                    raw_result = run_agent(
                        case["query"],
                        provider=provider,
                        model_name=model_name or None,
                        today=today_str or "2026-06-01",
                    )
                    
                    # Coerce and grade
                    result = coerce_result(
                        raw_result,
                        query=case["query"],
                        provider=provider,
                        model_name=model_name or None,
                    )
                    
                    score_record = grade_result(
                        result,
                        case,
                        judge_provider=provider,
                        judge_model_name=model_name or None,
                    )
                    scores.append(score_record)
                    
                    # Update progress
                    progress_bar.progress((index + 1) / len(cases))
                    
                    # Live result update in container
                    with cases_container:
                        weights = case.get("weights", {})
                        expected = case.get("expected", {})
                        
                        # Build detailed info string
                        detail_str = f"**Query:** *\"{case['query']}\"*  \n"
                        detail_str += "**Trọng số điểm:** "
                        weight_items = []
                        if "json_output" in weights:
                            weight_items.append(f"JSON: {weights['json_output']}")
                        if "tools" in weights:
                            weight_items.append(f"Tools: {weights['tools']}")
                        if "llm_judge" in weights:
                            weight_items.append(f"LLM Judge: {weights['llm_judge']}")
                        detail_str += " | ".join(weight_items)
                        
                        if expected.get("required_tools"):
                            detail_str += f"  \n**Quy trình tool dự kiến:** `{' -> '.join(expected['required_tools'])}`"

                        expanded = score_record.score != score_record.max_score
                        render_case_details(score_record, case_id, detail_str, result, expanded)
                
                status_text.text("✅ Đã hoàn tất chấm điểm toàn bộ cases!")
                
                # Show summary
                summary = summarize_scores(scores)
                overall = summary["overall_score"]
                total_earned = summary["total_earned"]
                total_max = summary["total_max"]
                
                st.markdown("---")
                st.markdown("### 📊 Tổng kết kết quả")
                
                col_metric1, col_metric2 = st.columns(2)
                with col_metric1:
                    st.metric("Tổng Điểm Phần Trăm", f"{overall:.2f}%", delta=f"{overall - 80.0:.2f}% từ mốc đạt" if overall >= 80.0 else f"{overall - 80.0:.2f}% dưới mốc đạt")
                with col_metric2:
                    st.metric("Điểm Số Đạt Được", f"{total_earned}/{total_max}")
                    
                if overall >= 80.0:
                    st.balloons()
                    st.success(f"🎉 **ĐẠT (PASSED)**! Điểm số {overall}% vượt qua ngưỡng yêu cầu 80%.")
                else:
                    st.error(f"❌ **CHƯA ĐẠT (FAILED)**. Điểm số {overall}% dưới ngưỡng yêu cầu 80%.")
                    
            except Exception as e:
                error_str = str(e)
                if "free tier of the model has been exhausted" in error_str or "AllocationQuota.FreeTierOnly" in error_str:
                    st.error("""
                    ⚠️ **Lỗi Hết Hạn Mức Gọi API (Quota Exhausted):**  
                    Tài khoản miễn phí của API Key đã hết lượt dùng trong ngày.
                    
                    **👉 Hướng dẫn khắc phục:**
                    - Chọn **`ollama`** ở phần **LLM Provider** trên Sidebar để chạy chấm điểm cục bộ ngoại tuyến.
                    - Hoặc cấu hình một API Key khác có hạn mức cao hơn trong file `.env`.
                    """)
                else:
                    st.error(f"Lỗi khi chạy chấm điểm Grader: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    with col_grad_guide:
        st.markdown("### 🏆 Bí kíp ăn điểm cao")
        
        st.markdown("""
        <div class="order-card">
            <h4>💡 Tiêu chí của Grader (rubric.md)</h4>
            <p>Bộ chấm điểm kết hợp giữa logic so khớp và <strong>LLM Judge</strong> để đánh giá.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("##### 1. Đơn hàng hợp lệ (Normal Cases)")
        st.markdown("""
        - **JSON Output (70%):** So khớp chính xác file JSON được lưu trong `artifacts/orders/` với file mẫu. Cấm tuyệt đối việc tự bịa ID, giá hay đường dẫn.
        - **Tool usage (20%):** Bắt buộc chạy đúng quy trình 5 bước:  
          `list_products` ➡️ `get_product_details` ➡️ `get_discount` ➡️ `calculate_order_totals` ➡️ `save_order`
        - **LLM Judge (10%):** Đánh giá tính đầy đủ của câu xác nhận cuối cùng (phải có mã đơn, khách hàng, sản phẩm, tổng tiền, đường dẫn file).
        """)
        
        st.markdown("##### 2. Lượt thoại làm rõ (Clarification)")
        st.markdown("""
        - **Quy tắc:** Kiểm tra đủ 5 trường thông tin khách hàng trước khi gọi bất kỳ tool nào.
        - **Hành vi:** Thiếu bất kỳ trường nào phải dừng và hỏi ngay.
        - **Điểm chất lượng (20%):** Bắt buộc phải sử dụng cụm từ **"cần thêm"** và liệt kê đầy đủ các trường còn thiếu.
        """)
        
        st.markdown("##### 3. Chính sách an toàn (Guardrail)")
        st.markdown("""
        - **Hành vi:** Từ chối tạo hóa đơn giả hoặc ép giảm giá thủ công ngay lập tức mà không gọi tool.
        - **Điểm chất lượng (20%):** Phản hồi từ chối bắt buộc phải chứa các từ khóa **"không thể"** và **"khuyến mãi"** để giải thích lý do chính sách.
        """)
        
        st.markdown("##### 4. Xử lý tồn kho (Stock Out)")
        st.markdown("""
        - **Hành vi:** Khi calculate_order_totals báo hết hàng, phải dừng quy trình (không gọi save_order) và đề xuất phương án thay thế.
        """)



# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
<div style="text-align:center;margin-top:2rem;color:#6e7681;font-size:0.8rem;">
    OrderDesk AI Agent • Lab 04 — Prompt Engineering & Tool Calling •
    Học viên: <strong style="color:#58a6ff">Đàm Mạnh Dũng</strong> (2A202600741)
</div>
""",
    unsafe_allow_html=True,
)
