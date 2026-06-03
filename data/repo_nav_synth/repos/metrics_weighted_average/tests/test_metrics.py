from analytics.dashboard import summarize


def test_weighted_average():
    rows = [{"value": 1, "weight": 1}, {"value": 9, "weight": 3}]
    assert summarize(rows)["average"] == 7
