from search.cache import load_index
from search.rank import rank_results
from search.badges import render_badge


def build_preview(query):
    index = load_index(query)
    ranked = rank_results(index)
    return [{"badge": render_badge(item)} for item in ranked]
