def percentage_discount(cents, percent):
    discount = round(cents * percent / 100)
    return cents - discount


def fixed_discount(cents, amount):
    return max(0, cents - amount)
