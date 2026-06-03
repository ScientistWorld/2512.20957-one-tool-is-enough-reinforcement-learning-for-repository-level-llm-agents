from shop.checkout import total_due


def test_fractional_discount_total():
    lines = [("notebook", 1299, 2)]
    assert total_due(lines, discount_percent=12.5, tax_rate=0.0825) == 2809
