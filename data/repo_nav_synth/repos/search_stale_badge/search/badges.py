def render_badge(item):
    return "fresh" if item.get("version") == "fresh" else "stale"
