from billing.invoice import payable_balance


def test_refund_is_capped():
    assert payable_balance(total=5000, refund=6500) == 0
