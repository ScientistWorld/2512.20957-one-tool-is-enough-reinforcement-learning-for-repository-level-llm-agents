from calendar_app.timezone import normalize_local
from calendar_app.parser import parse_iso


def next_run(local_start, zone):
    start = parse_iso(local_start)
    return normalize_local(start, zone)
