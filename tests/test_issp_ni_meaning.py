import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.issp_ni_meaning import next_to, resid_on, spearman_null_abs, corr_gap, growth, ism_table, main_mode, mode_kind, within_mode_gaps, wdi_series


def test_corr_gap():
    t = [1, 2, 3, 4, 5]
    d = pd.DataFrame({"V4": ["A"] * 5 + ["B"] * 5, "y": t + t,
                      "c": [1, 2, 3, 4, 5] + [5, 4, 3, 2, 1],
                      "d1": [1, 3, 2, 4, 5] + [1, 2, 3, 4, 5],
                      "d2": [1, 2, 3, 4, 5] + [1, 2, 3, 5, 4]})
    g, r = corr_gap(d, "y", ["c"], ["d1", "d2"])
    assert r.loc["A", "c"] == pytest.approx(1.0) and r.loc["B", "c"] == pytest.approx(-1.0)
    assert g.loc["A", "D"] == pytest.approx((0.9 + 1.0) / 2)
    assert g.loc["B", "差"] == pytest.approx((1.0 + 0.9) / 2 + 1.0)
    assert g.loc["A", "C"] == pytest.approx(1.0)


def test_mode_kind():
    assert [mode_kind(m) for m in [10, 24, 25, 30, 41, 42, 52, 60, 99]] == \
        ["調査員", "調査員", None, "自記式", "自記式", None, "調査員", "調査員", None]


def _modes():
    # A: 調査員4人(賛成1人)・自記式2人(賛成2人)、B: 調査員だけ、C: 自記式が1/11で少ない
    return pd.DataFrame({
        "V4": ["A"] * 6 + ["B"] * 3 + ["C"] * 11,
        "MODE": [10, 10, 20, 20, 31, 34] + [10] * 3 + [10] * 10 + [31],
        "V20": ["1", "4", "4", "4", "2", "1"] + ["1"] * 3 + ["1"] * 11,
        "WEIGHT": [1.0] * 20})


def test_within_mode_gaps():
    g = within_mode_gaps(_modes(), "V20", ["1", "2"], [])
    assert list(g.index) == ["A"]
    assert g["A"] == pytest.approx(100 - 25)
    g2 = within_mode_gaps(_modes(), "V20", ["1", "2"], [], min_share=0.09)
    assert sorted(g2.index) == ["A", "C"]


def test_within_mode_gaps_drops_unknown_mode():
    d = _modes()
    d.loc[0, "MODE"] = 99
    assert within_mode_gaps(d, "V20", ["1", "2"], [])["A"] == pytest.approx(100 - 0)


def test_main_mode():
    d = pd.DataFrame({"V4": ["A"] * 3 + ["B"] * 2 + ["C"] * 3, "MODE": [31, 31, 10, 10, 31, 10, 31, 99]})
    m = main_mode(d)
    assert m["A"] == "自記式" and pd.isna(m["B"]) and pd.isna(m["C"])


HTML = """<table><tr><td>　</td><td>問</td><td>すぐれている</td><td>劣っている</td><td>計</td></tr>
<tr><td>XIII (2013)</td><td>K20</td><td>44</td><td>7</td><td>100</td><td>(1,591)</td></tr>
<tr><td>VIII (1988)</td><td>×</td><td>　</td><td>　</td><td> </td></tr>
<tr><td>I (1953)</td><td>25</td><td>20</td><td>-</td><td>99</td><td>(2,254)</td></tr></table>"""


def test_ism_table():
    t = ism_table(HTML)
    assert list(t.index) == [1953, 2013]
    assert list(t.columns) == ["すぐれている", "劣っている", "計"]
    assert t.loc[2013, "すぐれている"] == 44 and t.loc[1953, "計"] == 99 and np.isnan(t.loc[1953, "劣っている"])


def test_wdi_series_and_growth():
    W = pd.DataFrame({"Country Name": ["x", "y"], "Country Code": ["JPN", "USA"],
                      "Indicator Name": ["g", "g"], "Indicator Code": ["G", "G"],
                      "1960": [100.0, 1.0], "1961": [np.nan, 1.0], "1965": [150.0, 1.0]})
    s = wdi_series(W, "JPN", "G")
    assert s.to_dict() == {1960: 100.0, 1965: 150.0}
    assert growth(s, [1965])[1965] == pytest.approx(50.0)
    assert growth(pd.Series({1960: 100.0, 1962: 110.0, 1963: 121.0}), [1963], lag=1)[1963] == pytest.approx(10.0)


def test_corr_gap_domain_mean_is_per_country():
    t = [1, 2, 3, 4, 5]
    d = pd.DataFrame({"V4": ["A"] * 5 + ["B"] * 5, "y": t + t, "c": t + t,
                      "d1": t + [5, 4, 3, 2, 1], "d2": t + t})
    g, _ = corr_gap(d, "y", ["c"], ["d1", "d2"])
    assert g.loc["A", "D"] == pytest.approx(1.0) and g.loc["B", "D"] == pytest.approx(0.0)


def test_within_mode_gaps_edge_cases():
    d = _modes()
    d["other"] = np.nan
    assert within_mode_gaps(d, "V20", ["1", "2"], [])["A"] == pytest.approx(75)
    only_iv = pd.DataFrame({"V4": ["A", "A"], "MODE": [10, 20], "V20": ["1", "4"], "WEIGHT": [1.0, 1.0]})
    for x in [only_iv, only_iv.assign(MODE=[31, 34])]:
        g = within_mode_gaps(x, "V20", ["1", "2"], [])
        assert g.empty and g.dtype == float
    tenth = pd.DataFrame({"V4": ["A"] * 10, "MODE": [10] * 9 + [31], "V20": ["4"] * 9 + ["1"], "WEIGHT": [1.0] * 10})
    assert within_mode_gaps(tenth, "V20", ["1", "2"], [])["A"] == pytest.approx(100)
    flip = tenth.assign(MODE=[31] * 9 + [10], V20=["1"] * 9 + ["4"])
    assert within_mode_gaps(flip, "V20", ["1", "2"], [])["A"] == pytest.approx(100)


def test_main_mode_country_without_other_mode():
    m = main_mode(pd.DataFrame({"V4": ["A", "A", "B", "B"], "MODE": [10, 20, 31, 31]}))
    assert m["A"] == "調査員" and m["B"] == "自記式"


def test_ism_table_single_line_and_stray_year():
    t = ism_table("<p>調査 (1999)</p>" + HTML.replace("\n", ""))
    assert list(t.index) == [1953, 2013]


def test_wdi_series_matches_both_keys():
    W = pd.DataFrame({"Country Name": ["y", "x", "x"], "Country Code": ["USA", "JPN", "JPN"],
                      "Indicator Name": ["g", "h", "g"], "Indicator Code": ["G", "H", "G"],
                      "1960": [1.0, 2.0, 3.0]})
    assert wdi_series(W, "JPN", "G").to_dict() == {1960: 3.0}


def test_spearman_null_abs():
    # n=3 の6通りの順位相関は 1, 0.5, 0.5, -0.5, -0.5, -1
    assert spearman_null_abs(3, 0.5) == pytest.approx(0.5)
    assert spearman_null_abs(3, 0.95) == pytest.approx(1.0)
    assert spearman_null_abs(4, 0.0) == pytest.approx(0.0)
    assert spearman_null_abs(4) == pytest.approx(spearman_null_abs(4, 0.95))


def test_resid_on_fits_without_key():
    x = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcK"))
    y = pd.Series([2.0, 4.0, 6.0, 0.0], index=list("abcK"))
    r = resid_on(y, x, "K")
    assert r[["a", "b", "c"]].abs().max() < 1e-9 and r["K"] == pytest.approx(-8.0)
    assert resid_on(y + 1, x, "K")["K"] == pytest.approx(-8.0)
    curved = resid_on(pd.Series([1.0, 4.0, 9.0, 0.0], index=list("abcK")), x, "K")
    assert curved["a"] == pytest.approx(1 / 3) and curved["b"] == pytest.approx(-2 / 3)


def test_next_to():
    x = pd.Series({"J": 10.0, "a": 9.0, "b": 1.0, "c": 5.0, "d": np.nan})
    assert next_to(x, "J", 2, True) == ["a", "c"]
    assert next_to(x, "J", 2, False) == ["b", "c"]
    assert next_to(x, "J", 5, True) == ["a", "c", "b"]
