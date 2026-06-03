from billing.refunds import apply_refund
from billing.currency import normalize_cents


def payable_balance(total, refund):
    total = normalize_cents(total)
    return apply_refund(total, refund)
