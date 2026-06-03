from shop.discounts import percentage_discount
from shop.taxes import apply_tax


def total_due(lines, discount_percent, tax_rate):
    subtotal = sum(price * quantity for _, price, quantity in lines)
    discounted = percentage_discount(subtotal, discount_percent)
    return apply_tax(discounted, tax_rate)
