from calendar_app.scheduler import next_run


def test_dst_boundary():
    assert next_run("2026-03-08T01:30", "America/New_York") == "2026-03-08T03:30"
