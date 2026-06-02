"""
Final end-to-end verification script.
Tests the complete agent flow with Qwen provider.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.graph import run_agent

def main():
    print("=" * 60)
    print("ORDERDESK AGENT — END-TO-END VERIFICATION")
    print("=" * 60)
    
    # Test 1: Complete order (should call all 5 tools)
    print("\n[Test 1] Complete order with all information...")
    result = run_agent(
        "Dat hang cho Nguyen Van A, so dien thoai 0912345678, "
        "email nva@test.com, giao hang tai 100 Le Loi Q1 TPHCM. "
        "Can 1 Logitech Pebble 2 M350s.",
        provider="qwen",
        today="2026-06-01",
    )
    print(f"  Provider: {result.provider}")
    print(f"  Tool calls: {[tc.name for tc in result.tool_calls]}")
    print(f"  Saved order: {'YES' if result.saved_order else 'NO'}")
    if result.saved_order:
        print(f"  Order ID: {result.saved_order.get('order_id')}")
        print(f"  Final total: {result.saved_order.get('pricing', {}).get('final_total'):,} VND")
    print(f"  Answer (first 200 chars): {result.final_answer[:200]}")
    
    assert result.saved_order is not None, "Order should be saved!"
    assert "save_order" in [tc.name for tc in result.tool_calls], "save_order must be called!"
    print("  [PASS] Test 1")
    
    # Test 2: Missing info (clarification required)
    print("\n[Test 2] Missing customer info (clarification case)...")
    result2 = run_agent(
        "Dat hang 2 tai nghe Sony WH-1000XM5.",
        provider="qwen",
        today="2026-06-01",
    )
    print(f"  Tool calls: {result2.tool_calls}")
    print(f"  Answer: {result2.final_answer[:300]}")
    
    # Should NOT call any tools - missing customer name, phone, email, address
    assert result2.tool_calls == [], f"Should not call tools when info missing: {result2.tool_calls}"
    print("  [PASS] Test 2")
    
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
