from reports.source import load_rows
from reports.csv import convert_csv
from reports.headers import printable_header


def export_report(printable=False):
    rows = load_rows()
    csv_text = convert_csv(rows)
    header = printable_header(rows) if printable else "Report"
    return header + "\n" + csv_text
