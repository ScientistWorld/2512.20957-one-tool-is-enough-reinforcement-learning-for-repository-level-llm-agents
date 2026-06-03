from crm.normalization import normalize_customer
from crm.labels import loyalty_label
from crm.rendering import format_receipt


def build_receipt(customer):
    normalized = normalize_customer(customer)
    label = loyalty_label(normalized)
    return format_receipt(label)
