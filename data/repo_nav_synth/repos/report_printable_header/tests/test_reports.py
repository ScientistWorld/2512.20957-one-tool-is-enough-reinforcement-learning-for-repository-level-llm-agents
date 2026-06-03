from reports.export import export_report


def test_printable_header():
    assert export_report(printable=True).startswith("Quarterly")
