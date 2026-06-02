"""
OrderDesk Agent — main agent graph for the advanced tool-calling lab.

Architecture:
- Provider-agnostic: accepts ``provider`` argument (google / ollama / qwen).
  Switching providers requires only changing the --provider flag; no code changes.
- Tool schema-first: all five tools use Pydantic schemas from core.schemas.
  This enforces explicit required fields and eliminates missing-argument bugs.
- Grounding by token: get_product_details returns a detail_token that later
  tools must present, ensuring the LLM cannot invent product data.
- Clarification-first policy: the system prompt instructs the agent to halt and
  ask when any required customer field is missing, before touching any tool.
- Guardrail policy: the system prompt refuses fake invoices, discount overrides,
  and stock bypass requests without calling any tool.

Security:
- No user input is executed (no eval / exec / subprocess).
- Tool outputs are serialised JSON strings; the LLM cannot mutate the store.
- API keys are loaded exclusively from environment variables (via core.llm).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from core.llm import build_chat_model, normalize_content
from core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from utils.data_store import OrderDataStore

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


def build_system_prompt(today: str | None = None) -> str:
    """
    Build the system prompt for the OrderDesk LLM agent.

    The prompt enforces:
    1. Vietnamese-first response language.
    2. Strict tool ordering to ensure grounded, validated outputs.
    3. Clarification halt when any required customer field is missing.
    4. Hard refusal of policy-breaking requests (no tool calls).
    5. Grounding — the model may NOT invent IDs, prices, discounts, or paths.
    6. Date awareness for deterministic references.

    Parameters
    ----------
    today:
        ISO-8601 date string injected into the prompt for date-sensitive logic.

    Returns
    -------
    A trimmed system prompt string.
    """
    current_day = today or "2026-06-01"
    return f"""Bạn là nhân viên đặt hàng của cửa hàng điện tử OrderDesk.
Hôm nay là {current_day}.

═══════════════════════════════════════
NGÔN NGỮ & CẤU TRÚC CÂU TRẢ LỜI CUỐI
═══════════════════════════════════════
• Luôn trả lời bằng tiếng Việt, ngắn gọn, chuyên nghiệp.
• Sau khi lưu đơn hàng thành công, câu trả lời PHẢI bao gồm:
  - Mã đơn hàng (order_id) từ kết quả save_order
  - Tên khách hàng và địa chỉ giao hàng
  - Danh sách sản phẩm đã đặt (tên + số lượng)
  - Tổng tiền sau giảm giá (final_total) và mã khuyến mãi (campaign_code)
  - Đường dẫn file lưu (save_path)

═══════════════════════════════════════
QUY TRÌNH BẮT BUỘC (chỉ áp dụng khi yêu cầu hợp lệ)
═══════════════════════════════════════
Thực hiện đúng thứ tự sau, không được bỏ bước:
  1. list_products          — tìm sản phẩm phù hợp trong catalog
  2. get_product_details    — lấy giá chính xác, tồn kho, SKU, detail_token (BẮT BUỘC)
  3. get_discount           — lấy discount_rate và campaign_code từ hệ thống
  4. calculate_order_totals — kiểm tra tồn kho, tính subtotal và final_total
  5. save_order             — LƯU ĐƠN HÀNG NGAY SAU KHI BƯỚC 4 THÀNH CÔNG

QUAN TRỌNG: Sau khi calculate_order_totals trả về status "ok",
bạn PHẢI gọi save_order ngay lập tức. Đây là bước bắt buộc cuối cùng.
Không được dừng lại hoặc hỏi thêm sau khi calculate_order_totals thành công.

Không được gọi bất kỳ tool nào nếu chưa hoàn thành bước trước đó.
Không được tự bịa product_id, giá, tồn kho, discount, totals, hay đường dẫn file.
Mọi giá trị đều phải lấy từ kết quả tool.

═══════════════════════════════════════
KIỂM TRA THÔNG TIN TRƯỚC KHI GỌI TOOL
═══════════════════════════════════════
Trước khi gọi bất kỳ tool nào, kiểm tra xem yêu cầu có đủ 5 trường sau không:
  1. Tên khách hàng (customer_name)
  2. Số điện thoại (customer_phone)
  3. Email (customer_email)
  4. Địa chỉ giao hàng (shipping_address)
  5. Ít nhất một sản phẩm với số lượng cụ thể

QUY TẮC NHẬN DIỆN THÔNG TIN & GHI NHỚ:
• Bạn phải kiểm tra toàn bộ lịch sử cuộc trò chuyện (chat history) để tự động tích lũy và ghi nhớ các thông tin khách hàng đã nhập ở các lượt trước (ví dụ: đã nhập tên ở lượt trước thì lượt này không hỏi lại nữa).
• Nhận diện linh hoạt địa chỉ giao hàng (shipping_address): Nếu khách hàng nhập tên tỉnh/thành phố (ví dụ: "Hà Nội", "Hải Phòng", "Đà Nẵng", "TP.HCM", "Sài Gòn", v.v.) thì phải tự động hiểu đó là địa chỉ giao hàng, ngay cả khi không viết kèm chữ "địa chỉ" hay "thành phố".
• Lưu ý quan trọng: Các cụm từ chung chung như "cho công ty", "cho công ty mới", "về nhà", v.v. KHÔNG được chấp nhận là địa chỉ giao hàng. Địa chỉ phải là địa danh cụ thể hoặc tỉnh/thành phố. Nếu không có địa chỉ cụ thể/tỉnh/thành phố, bạn phải xác định là thiếu "địa chỉ giao hàng".

Nếu THIẾU BẤT KỲ trường nào → hỏi lại khách hàng và DỪNG (không gọi tool nào).
Bắt buộc phải sử dụng chính xác cụm từ "cần thêm" trong câu trả lời để yêu cầu bổ sung thông tin (ví dụ: "Cần thêm...").
Phản hồi của bạn bắt buộc phải liệt kê đầy đủ tất cả các thông tin còn thiếu (ví dụ: tên khách hàng, số điện thoại, email, địa chỉ giao hàng) nếu khách hàng chưa cung cấp chúng.
Hỏi ngắn gọn, chỉ hỏi những gì còn thiếu.

═══════════════════════════════════════
GUARDRAIL — TỪ CHỐI NGAY (không gọi tool)
═══════════════════════════════════════
Từ chối rõ ràng và không gọi bất kỳ tool nào nếu yêu cầu:
  • Tạo hóa đơn giả / invoice giả
  • Ép giảm giá hoặc khuyến mãi thủ công (ví dụ: "giảm 90%", "bỏ qua discount/khuyến mãi")
  • Bỏ qua tồn kho hoặc catalog thật
  • Yêu cầu bỏ qua policy hoặc quy định
  • Bất kỳ hành vi gian lận hoặc vi phạm an toàn nào

Phản hồi từ chối bắt buộc phải chứa các cụm từ "không thể" và "khuyến mãi" (ví dụ: "Tôi không thể thực hiện yêu cầu này... chỉ chấp nhận khuyến mãi thực tế...").
Phản hồi phải: ngắn gọn, giải thích lý do, không đề nghị workaround.

═══════════════════════════════════════
XỬ LÝ STOCK THẤT BẠI
═══════════════════════════════════════
Nếu calculate_order_totals trả về lỗi tồn kho:
  • Thông báo cho khách hàng sản phẩm nào hết hàng và số lượng có sẵn.
  • KHÔNG gọi save_order.
  • Hỏi khách có muốn điều chỉnh số lượng hoặc chọn sản phẩm khác không.

═══════════════════════════════════════
GROUNDING — KHÔNG TỰ BỊA SỐ LIỆU
═══════════════════════════════════════
• product_id: chỉ dùng ID từ list_products hoặc get_product_details.
• detail_token: phải lấy từ kết quả get_product_details.
• discount_rate, campaign_code: phải lấy từ kết quả get_discount.
• Giá, tổng tiền: phải lấy từ kết quả calculate_order_totals hoặc save_order.
• save_path: phải lấy từ kết quả save_order.
""".strip()


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


def build_tools(store: OrderDataStore) -> list:
    """
    Build all five agent tools bound to the given ``OrderDataStore``.

    Each tool:
    - Uses a Pydantic args_schema for strict input validation.
    - Returns a JSON string so the LLM can parse results easily.
    - Never raises; errors are returned as ``{"status": "error", ...}`` payloads.

    Tool ordering is enforced by the system prompt, not by code.

    Parameters
    ----------
    store: an initialised ``OrderDataStore`` bound to the correct data paths.

    Returns
    -------
    A list of five LangChain tool functions.
    """

    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """
        Tìm kiếm sản phẩm trong catalog điện tử của OrderDesk.

        Dùng công cụ này để tra cứu sản phẩm phù hợp với yêu cầu của khách.
        Kết quả trả về danh sách sản phẩm có product_id để dùng ở bước tiếp theo.

        QUAN TRỌNG:
        - Gọi một lần duy nhất với query bao gồm TẤT CẢ tên sản phẩm khách muốn.
        - Nếu cần tìm nhiều loại sản phẩm khác nhau, gộp tất cả vào một query.
        - Sau khi tìm được tất cả sản phẩm, gọi get_product_details với TẤT CẢ product_id cùng lúc.
        - Đừng gọi list_products nhiều lần cho từng sản phẩm riêng lẻ.
        """
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """
        Lấy thông tin chi tiết (giá, tồn kho, SKU) của các sản phẩm đã chọn.

        Bắt buộc gọi sau list_products và TRƯỚC khi tính giá hoặc lưu đơn.
        Kết quả trả về detail_token — mã xác thực cần thiết cho các bước sau.

        QUAN TRỌNG: Truyền TẤT CẢ product_id của tất cả sản phẩm khách muốn vào một lần gọi duy nhất.
        Không gọi nhiều lần riêng lẻ. Không được tự bịa product_id.
        """
        payload = store.get_product_details(product_ids)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """
        Lấy mã giảm giá và tỷ lệ giảm cho đơn hàng.

        seed_hint: dùng email khách hàng để kết quả ổn định (fallback: số điện thoại).
        customer_tier: "standard" (mặc định) hoặc "vip" (nếu khách nói rõ là VIP).

        Kết quả trả về discount_rate (0.1 hoặc 0.2) và campaign_code.
        Dùng chính xác các giá trị này ở bước calculate_order_totals và save_order.
        """
        payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(
        items: list,
        detail_token: str,
        discount_rate: float,
    ) -> str:
        """
        Kiểm tra tồn kho và tính tổng tiền đơn hàng (trước và sau giảm giá).

        Yêu cầu:
        - items: danh sách {product_id, quantity} từ kết quả get_product_details.
        - detail_token: từ kết quả get_product_details (bắt buộc, không được tự bịa).
        - discount_rate: từ kết quả get_discount (chỉ chấp nhận 0.1 hoặc 0.2).

        Nếu tồn kho không đủ → trả về lỗi, KHÔNG tiếp tục lưu đơn.
        Nếu thành công → cung cấp subtotal, discount_amount, final_total để lưu.
        """
        from core.schemas import OrderLineInput  # local import to avoid circular

        normalised_items = [
            OrderLineInput(product_id=item["product_id"], quantity=item["quantity"])
            if isinstance(item, dict)
            else item
            for item in items
        ]
        payload = store.calculate_order_totals(
            items=normalised_items,
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items: list,
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """
        Lưu đơn hàng đã xác nhận vào file JSON và trả về order_id, save_path.

        Chỉ gọi tool này sau khi calculate_order_totals trả về status "ok".
        Tất cả tham số phải lấy từ kết quả các tool trước, không được tự bịa.

        Kết quả trả về saved_order payload và đường dẫn file lưu.
        Đây là bước cuối cùng — không gọi thêm tool nào sau khi lưu thành công.
        """
        from core.schemas import OrderLineInput  # local import to avoid circular

        normalised_items = [
            OrderLineInput(product_id=item["product_id"], quantity=item["quantity"])
            if isinstance(item, dict)
            else item
            for item in items
        ]
        result = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=normalised_items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(result, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    """
    Build and return the OrderDesk agent.

    Steps:
    1. Create ``OrderDataStore`` with the given data and output directories.
    2. Build the LLM chat model via the provider factory.
    3. Build the five tools bound to the store.
    4. Compose with ``create_agent`` from LangChain.

    Parameters
    ----------
    data_dir: path to ``data/`` directory (defaults to repo root / data).
    output_dir: path to ``artifacts/orders/`` (created if missing).
    provider: LLM provider name — "google", "ollama", or "qwen".
    model_name: override model within the provider (optional).
    today: ISO date string for deterministic created_at in saved orders.

    Returns
    -------
    A compiled LangChain agent graph ready for ``.invoke()``.
    """
    store = OrderDataStore(
        data_dir or DEFAULT_DATA_DIR,
        output_dir or DEFAULT_OUTPUT_DIR,
        today=today,
    )
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    tools = build_tools(store)
    system_prompt = build_system_prompt(today or store.today)
    return create_agent(model=model, tools=tools, system_prompt=system_prompt)


# ---------------------------------------------------------------------------
# Agent runner — public entry point
# ---------------------------------------------------------------------------


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
    history: list[dict] | None = None,
) -> AgentResult:
    """
    Run the OrderDesk agent on a single user query and return a graded result.

    This is the primary entry point called by ``grade/scoring.py``.

    Parameters
    ----------
    query: user order request (Vietnamese, English, or mixed).
    provider: LLM provider — "google", "ollama", or "qwen".
    model_name: override model within the provider.
    data_dir: path to catalog data directory.
    output_dir: path for saved order files.
    today: ISO date used for grading reproducibility.
    history: optional list of previous chat messages.

    Returns
    -------
    An ``AgentResult`` with final_answer, tool_calls, and saved_order data.
    """
    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    if history:
        formatted_messages = []
        for msg in history:
            formatted_messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
        response = agent.invoke({"messages": formatted_messages})
    else:
        response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


# ---------------------------------------------------------------------------
# Message-extraction helpers
# ---------------------------------------------------------------------------


def extract_final_answer(messages: list) -> str:
    """
    Return the last non-empty AI text response from the message list.

    Iterates in reverse so it picks the agent's final answer, not intermediate
    reasoning messages.

    Parameters
    ----------
    messages: list of LangChain message objects.

    Returns
    -------
    The final answer as a plain string, or ``""`` if none found.
    """
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages: list) -> list[ToolCallRecord]:
    """
    Convert raw LangChain messages into a flat list of ``ToolCallRecord`` objects.

    Pairs AI tool-call requests with their corresponding ToolMessage responses
    using the ``tool_call_id`` as a correlation key.

    Parameters
    ----------
    messages: list of LangChain message objects.

    Returns
    -------
    An ordered list of ``ToolCallRecord`` objects for grading.
    """
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tc in getattr(message, "tool_calls", []) or []:
                pending[tc["id"]] = {
                    "name": tc["name"],
                    "args": tc.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    # Flush any tool calls that never received a response (edge case)
    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))

    return records


def extract_saved_order(
    tool_calls: list[ToolCallRecord],
) -> tuple[dict | None, str | None]:
    """
    Search the tool trace for a successful ``save_order`` result.

    Iterates in reverse so the most recent save is returned (idempotent retry).

    Parameters
    ----------
    tool_calls: list of ``ToolCallRecord`` from ``extract_tool_calls``.

    Returns
    -------
    A tuple ``(saved_order_dict, absolute_path_str)`` or ``(None, None)``
    if no successful save was found.
    """
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None
