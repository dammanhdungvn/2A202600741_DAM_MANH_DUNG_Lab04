"""
Quick unit test script for verifying the data store logic.
Run: python src/_test_unit.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import tempfile

from src.utils.data_store import OrderDataStore
from src.core.schemas import OrderLineInput


def run_tests():
    with tempfile.TemporaryDirectory() as tmp:
        store = OrderDataStore(Path("data"), Path(tmp), today="2026-06-01")

        # Test 1: gaming bundle
        token = store.build_detail_token(["LT-001", "MS-001", "MN-002"])
        result = store.save_order(
            customer_name="Nguyen Lan Anh",
            customer_phone="0901234567",
            customer_email="lananh@example.com",
            shipping_address="18 Nguyen Hue, Quan 1, TPHCM",
            items=[
                OrderLineInput(product_id="LT-001", quantity=1),
                OrderLineInput(product_id="MS-001", quantity=2),
                OrderLineInput(product_id="MN-002", quantity=1),
            ],
            detail_token=token,
            discount_rate=0.1,
            campaign_code="FLASH-10",
        )
        expected = json.loads(
            (Path("data") / "expected_orders" / "gaming_bundle_exact_match.json").read_text(encoding="utf-8")
        )
        assert result["saved_order"]["order_id"] == expected["order_id"], "order_id mismatch"
        assert result["saved_order"]["pricing"] == expected["pricing"], "pricing mismatch"
        assert result["saved_order"]["save_path"] == expected["save_path"], f"save_path: {result['saved_order']['save_path']} != {expected['save_path']}"
        print(f"[PASS] Test 1: gaming_bundle order_id={result['saved_order']['order_id']}")

        # Test 2: office workstation
        token2 = store.build_detail_token(["DK-001", "KB-002", "LT-004", "MN-001"])
        result2 = store.save_order(
            customer_name="Tran Hoang Anh",
            customer_phone="0982345678",
            customer_email="hoanganh@example.com",
            shipping_address="102 Le Van Sy, Phu Nhuan, TPHCM",
            items=[
                OrderLineInput(product_id="DK-001", quantity=1),
                OrderLineInput(product_id="KB-002", quantity=1),
                OrderLineInput(product_id="LT-004", quantity=1),
                OrderLineInput(product_id="MN-001", quantity=1),
            ],
            detail_token=token2,
            discount_rate=0.2,
            campaign_code="FLASH-20",
        )
        expected2 = json.loads(
            (Path("data") / "expected_orders" / "office_workstation_bundle.json").read_text(encoding="utf-8")
        )
        assert result2["saved_order"]["order_id"] == expected2["order_id"], "order_id2 mismatch"
        assert result2["saved_order"]["pricing"] == expected2["pricing"], "pricing2 mismatch"
        assert result2["saved_order"]["save_path"] == expected2["save_path"], f"save_path2 mismatch: {result2['saved_order']['save_path']}"
        print(f"[PASS] Test 2: office_workstation order_id={result2['saved_order']['order_id']}")

        # Test 3: clarification guard
        # Test that detail_token validation works
        bad_token = "DET-INVALID00"
        calc_result = store.calculate_order_totals(
            items=[OrderLineInput(product_id="LT-001", quantity=1)],
            detail_token=bad_token,
            discount_rate=0.1,
        )
        assert calc_result["status"] == "error", "Should reject invalid token"
        print("[PASS] Test 3: detail_token validation works")

        # Test 4: stock validation
        calc_result2 = store.calculate_order_totals(
            items=[OrderLineInput(product_id="HD-001", quantity=12)],  # only 9 in stock
            detail_token=store.build_detail_token(["HD-001"]),
            discount_rate=0.1,
        )
        assert calc_result2["status"] == "error", "Should reject insufficient stock"
        assert "Insufficient stock" in calc_result2["errors"][0], "Error message should mention stock"
        print("[PASS] Test 4: stock validation works")

        print("\n[ALL TESTS PASSED]")


if __name__ == "__main__":
    run_tests()
