from crm.receipts import build_receipt


def test_premium_receipt_label():
    customer = {"name": "Ada", "tier": "premium"}
    assert "premium" in build_receipt(customer)
