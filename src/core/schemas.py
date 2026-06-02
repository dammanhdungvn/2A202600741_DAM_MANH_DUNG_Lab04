"""
schemas.py — Pydantic models and dataclasses for the OrderDesk agent.

This module defines:
- Input schemas for each of the five agent tools (used for strict validation)
- ``AgentResult`` — the structured return type of ``run_agent``
- ``ToolCallRecord`` — a record of a single tool invocation
- ``ProductRecord`` — internal representation of a catalog entry
- ``OrderLineInput`` — a single order line item

All models use ``Field`` descriptions which are forwarded to the LLM as
part of the tool schema, helping guide accurate tool usage.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ProductRecord(BaseModel):
    """Internal representation of a single product from the catalog JSON."""

    product_id: str
    sku: str
    name: str
    category: str
    brand: str
    unit_price: int
    stock: int
    warranty_months: int
    tags: list[str] = Field(default_factory=list)
    description: str


class OrderLineInput(BaseModel):
    """A single product line to include in an order or totals calculation."""

    product_id: str = Field(..., description="Stable product ID from the product catalog, for example LT-001.")
    quantity: int = Field(..., ge=1, description="Requested quantity. Must be at least 1.")


class ListProductsInput(BaseModel):
    """Input schema for the ``list_products`` tool."""

    query: str | None = Field(default=None, description="Free-text search query using product names, brands, or features.")
    category: str | None = Field(default=None, description="Optional category filter such as laptop, monitor, or mouse.")
    max_unit_price: int | None = Field(default=None, ge=0, description="Optional maximum unit price in VND.")
    required_tags: list[str] = Field(
        default_factory=list,
        description="Optional tags or feature hints such as wireless, office, gaming, or anc.",
    )
    in_stock_only: bool = Field(default=True, description="When true, return only products with stock > 0.")
    limit: int = Field(default=8, ge=1, le=20, description="Maximum number of products to return.")


class ProductDetailInput(BaseModel):
    """Input schema for the ``get_product_details`` tool."""

    product_ids: list[str] = Field(
        ...,
        min_length=1,
        description="One or more product IDs returned by list_products.",
    )


class DiscountInput(BaseModel):
    """Input schema for the ``get_discount`` tool."""

    seed_hint: str = Field(
        ...,
        description="Stable seed used to simulate a random campaign. Prefer customer email; fallback to phone.",
    )
    customer_tier: str = Field(default="standard", description="Customer segment. Use standard unless the user clearly states VIP.")


class CalculateTotalsInput(BaseModel):
    """Input schema for the ``calculate_order_totals`` tool."""

    items: list[OrderLineInput] = Field(
        ...,
        min_length=1,
        description="Normalized line items using exact product IDs and quantities.",
    )
    detail_token: str = Field(
        ...,
        description="Validation token returned by get_product_details for this product set.",
    )
    discount_rate: float = Field(..., description="Discount rate returned by get_discount. Supported values are 0.1 or 0.2.")


class SaveOrderInput(BaseModel):
    """Input schema for the ``save_order`` tool — the final step."""

    customer_name: str = Field(..., description="Customer full name.")
    customer_phone: str = Field(..., description="Customer phone number.")
    customer_email: str = Field(..., description="Customer email address.")
    shipping_address: str = Field(..., description="Shipping destination in free text.")
    items: list[OrderLineInput] = Field(..., min_length=1, description="Final product lines with exact IDs and quantities.")
    detail_token: str = Field(..., description="Validation token returned by get_product_details for this product set.")
    discount_rate: float = Field(..., description="Discount rate returned by get_discount.")
    campaign_code: str = Field(..., description="Campaign code returned by get_discount.")
    customer_tier: str = Field(default="standard", description="Customer segment associated with the discount.")
    notes: str = Field(default="", description="Optional internal note. Keep it short.")


class ToolCallRecord(BaseModel):
    """Records a single tool invocation made by the agent during a run."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    output: str = ""


class AgentResult(BaseModel):
    """
    Structured result returned by ``run_agent``.

    Attributes
    ----------
    query:
        The original user query.
    final_answer:
        The agent's final human-readable response in Vietnamese.
    tool_calls:
        Ordered list of tool invocations made during the run.
    provider:
        LLM provider used (google, qwen, ollama).
    model_name:
        Specific model name if overridden; None to use default from env.
    saved_order:
        The full order JSON payload if an order was saved; None otherwise.
    saved_order_path:
        POSIX relative path to the saved JSON file; None if no order was saved.
    """

    query: str
    final_answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    provider: str = "google"
    model_name: str | None = None
    saved_order: dict[str, Any] | None = None
    saved_order_path: str | None = None
