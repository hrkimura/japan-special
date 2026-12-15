import pandas as pd

from scripts.joblock_fig import dissat_search_table


def test_dissat_search_table_filters_by_dissatisfied_count():
    rows = []
    for c, n_dis, n_sat in [("A", 30, 70), ("B", 29, 10)]:
        rows += [{"country": c, "dissat": 1.0, "search": 1.0 if i < 12 else 0.0, "w": 1.0} for i in range(n_dis)]
        rows += [{"country": c, "dissat": 0.0, "search": 0.0, "w": 1.0} for _ in range(n_sat)]
    t = dissat_search_table(pd.DataFrame(rows))
    assert list(t.index) == ["A"]
    assert t.loc["A", "dissat"] == 0.3 and t.loc["A", "search"] == 0.4 and t.loc["A", "n"] == 30
