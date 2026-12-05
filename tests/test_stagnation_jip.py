import numpy as np
import pandas as pd

from scripts.stagnation_jip import _year_table, contributions, period_mean


def test_year_table_parses_jip_layout():
    raw = pd.DataFrame([[None, None, "title", None, None, None, None],
                        ["JIP部門分類", None, 1994, 1995.0, 1996.0, "95-00", 1995],
                        [1, "農業", None, 0.1, 0.2, 9, 9],
                        [2, "林業", None, -0.1, 0.0, 9, 9],
                        [None, None, None, None, None, None, None],
                        ["注", "集計部門", None, None, None, None, None],
                        [202, "市場経済", None, "-", 0.1, 9, 9],
                        [201, "マクロ", None, 0.05, 0.1, 9, 9]])
    t, names = _year_table(raw)
    assert list(t.index) == [1, 2, 202, 201] and list(t.columns) == [1994, 1995, 1996]
    assert t.index.dtype.kind == "i" and t.columns.dtype.kind == "i" and np.isnan(t.loc[202, 1995])
    assert np.isclose(t.loc[2, 1995], -0.1) and names[201] == "マクロ"


def test_contributions_use_average_shares_of_members():
    tfp = pd.DataFrame({2000: [0.1, 0.2, 9.0], 2001: [0.1, 0.0, 9.0]}, index=[1, 2, 3])
    nv = pd.DataFrame({2000: [100.0, 100.0, 1e6], 2001: [300.0, 100.0, 1e6]}, index=[1, 2, 3])
    c = contributions(tfp, nv, [1, 2])
    assert list(c.columns) == [2001] and list(c.index) == [1, 2]
    s1 = (0.5 + 0.75) / 2
    assert np.isclose(c.loc[1, 2001], s1 * 0.1) and np.isclose(c.loc[2, 2001], (1 - s1) * 0.0)


def test_period_mean():
    c = pd.DataFrame({1995: [1.0], 2000: [3.0], 2010: [10.0]}, index=["a"])
    pm = period_mean(c, {"p1": (1995, 2007), "p2": (2008, 2019)})
    assert pm.loc["a", "p1"] == 2.0 and pm.loc["a", "p2"] == 10.0


def test_contributions_skip_years_without_tfp():
    tfp = pd.DataFrame({2000: [0.1], 2001: [0.1], 2002: [np.nan]}, index=[1])
    nv = pd.DataFrame({2000: [1.0], 2001: [1.0], 2002: [1.0]}, index=[1])
    assert list(contributions(tfp, nv, [1]).columns) == [2001]
