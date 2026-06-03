from search.preview import build_preview


def test_badge_refreshes():
    assert build_preview("python")[0]["badge"] == "fresh"
