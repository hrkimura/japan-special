import numpy as np
import pandas as pd
import pytest

from scripts.joblock_more import explain_japan, growth, rank_low, wvs_1990


def test_wvs_1990_filters_and_weights():
    w = pd.DataFrame({
        "S002VS": [2, 2, 2, 2, 3, 2, 2],
        "COUNTRY_ALPHA": ["JPN", "JPN", "JPN", "JPN", "JPN", "USA", "USA"],
        "X028": [1, 2, 3, 1, 1, 1, 1],
        "C033": [2, 8, 10, -1, 1, 6, 10],
        "C034": [5, -2, 7, 3, 3, 4, 11],
        "S017": [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]})
    t = wvs_1990(w)
    assert t.loc["JPN", "n"] == 2
    assert t.loc["JPN", "jobsat"] == pytest.approx((2 * 3 + 8) / 4)
    assert t.loc["JPN", "low"] == pytest.approx(0.75)
    assert t.loc["JPN", "free"] == pytest.approx(5)
    assert t.loc["USA", "free"] == pytest.approx(4)
    assert t.loc["USA", "low"] == 0


def test_rank_low():
    s = pd.Series({"A": 1.0, "B": 3.0, "C": 3.0, "D": 0.5})
    assert rank_low(s, "D") == 1 and rank_low(s, "C") == 3


def test_growth():
    p = pd.DataFrame({"countrycode": ["A", "A", "A", "B", "B"], "year": [2000, 2001, 2010, 2000, 2010],
                      "pc": [100.0, 999.0, 121.0, 50.0, 50.0]})
    g = growth(p, 2000, 2010)
    assert g["A"] == pytest.approx((1.21 ** 0.1 - 1) * 100)
    assert g["B"] == pytest.approx(0)


def test_explain_japan():
    x = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "JPN": 6.0, "E": np.nan})
    y = pd.Series({"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4, "JPN": 0.9, "E": 0.5, "F": 0.2})
    r = explain_japan(y, x)
    assert r["n"] == 5
    assert r["rho"] == pytest.approx(1.0)
    assert r["jp_pct"] == 1.0
    # 直線 y = 0.1x、日本の予測 0.6、他国平均 0.25 → (0.6-0.25)/(0.9-0.25)
    assert r["explained"] == pytest.approx(0.35 / 0.65)
    r2 = explain_japan(-y, x)
    assert r2["rho"] == pytest.approx(-1.0) and r2["explained"] == pytest.approx(0.35 / 0.65)


def test_wvs_1990_bounds():
    w = pd.DataFrame({
        "S002VS": [2] * 6,
        "COUNTRY_ALPHA": ["A", "A", "A", "A", "B", "B"],
        "X028": [1] * 6,
        "C033": [1, 4, 5, 11, 10, 10],
        "C034": [1, 10, 2, 5, -1, 0],
        "S017": [1.0, 1.0, 2.0, 1.0, 1.0, 1.0]})
    t = wvs_1990(w)
    assert t.loc["A", "n"] == 3
    assert t.loc["A", "low"] == pytest.approx(2 / 4)
    assert t.loc["A", "free"] == pytest.approx((1 + 10 + 2 * 2) / 4)
    assert pd.isna(t.loc["B", "free"]) and t.loc["B", "jobsat"] == 10


def test_explain_japan_pct_ties():
    x = pd.Series({"A": 1.0, "B": 2.0, "JPN": 2.0})
    y = pd.Series({"A": 0.1, "B": 0.3, "JPN": 0.5})
    assert explain_japan(y, x)["jp_pct"] == 0.5
