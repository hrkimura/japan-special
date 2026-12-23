import numpy as np
import pandas as pd
import pytest

from scripts.joblock_r2 import OBJ, SUBJ, adj_r2, complete, country_r2, judge, percentile, r2_set


def test_sets_split_without_overlap_except_attributes():
    from scripts.joblock_cause import BLOCKS
    attr = set(BLOCKS["属性"])
    assert set(OBJ) & set(SUBJ) == attr
    assert "v25" in SUBJ and "v25" not in OBJ
    assert "hours" in OBJ and "hours" not in SUBJ
    assert "age2" in OBJ


def _toy(n, b_o, b_s, seed, country="XX"):
    rng = np.random.default_rng(seed)
    o, s = rng.normal(size=n), rng.normal(size=n)
    y = b_o * o + b_s * s + rng.normal(size=n)
    return pd.DataFrame({"y": y, "o": o, "s": s, "w": 1.0, "country": country})


def test_adj_r2_matches_ols_and_drops_constant_column():
    g = _toy(500, 1.0, 0.0, 0)
    g["const"] = 3.0
    r = adj_r2(g.y, g[["o", "const"]], g.w)
    import statsmodels.api as sm
    ref = sm.OLS(g.y, sm.add_constant(g[["o"]])).fit().rsquared_adj
    assert r == pytest.approx(ref)


def test_adj_r2_uses_weights():
    g = _toy(400, 1.0, 0.0, 1)
    g.loc[g.index[:200], "y"] = np.random.default_rng(2).normal(size=200)
    w = pd.Series(np.r_[np.full(200, 0.01), np.full(200, 1.0)], index=g.index)
    assert adj_r2(g.y, g[["o"]], w) > adj_r2(g.y, g[["o"]], g.w)


def test_r2_set_increments():
    g = _toy(2000, 1.0, 0.5, 3)
    r = r2_set(g, "y", ["o"], ["s"])
    assert r["n"] == 2000
    assert r["r2_obj"] == pytest.approx(1 / 2.25, abs=0.04)
    assert r["r2_subj"] == pytest.approx(0.25 / 2.25, abs=0.04)
    assert r["d_subj"] == pytest.approx(r["r2_all"] - r["r2_obj"])
    assert r["d_obj"] == pytest.approx(r["r2_all"] - r["r2_subj"])
    assert r["d_subj"] > 0.05 and r["d_obj"] > 0.3


def test_complete_and_country_r2_min_n():
    a = _toy(300, 1.0, 0.0, 4, "AA")
    b = _toy(150, 1.0, 0.0, 5, "BB")
    c = _toy(250, 0.0, 1.0, 6, "CC")
    a.loc[a.index[:120], "s"] = np.nan
    d = pd.concat([a, b, c], ignore_index=True)
    assert len(complete(d, "y", ["o"], ["s"])) == 180 + 150 + 250
    t = country_r2(d, "y", ["o"], ["s"], min_n=180)
    assert list(t.index) == ["AA", "CC"]
    assert t.loc["AA", "n"] == 180
    assert t.loc["AA", "r2_obj"] > t.loc["CC", "r2_obj"]
    assert t.loc["CC", "d_subj"] > t.loc["AA", "d_subj"]


def test_percentile_ends_and_ties():
    s = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0})
    assert percentile(s, "A") == 0
    assert percentile(s, "E") == 1
    assert percentile(s, "C") == 0.5
    assert percentile(pd.Series({"A": 1.0, "B": 1.0, "C": 2.0}), "A") == 0


def test_judge_boundaries():
    assert judge({"d_subj": 0.75, "r2_obj": 0.25, "d_obj": 0.9}) == "日本は本人の評価の比重が大きい"
    assert judge({"d_subj": 0.75, "r2_obj": 0.9, "d_obj": 0.25}) == "日本は本人の評価の比重が大きい"
    assert judge({"d_subj": 0.74, "r2_obj": 0.1, "d_obj": 0.1}) == "一部だけ"
    assert judge({"d_subj": 0.9, "r2_obj": 0.26, "d_obj": 0.26}) == "一部だけ"
    assert judge({"d_subj": 0.25, "r2_obj": 0.75, "d_obj": 0.0}) == "日本と他国で違わない"
    assert judge({"d_subj": 0.5, "r2_obj": 0.76, "d_obj": 0.5}) == "一部だけ"
    assert judge({"d_subj": 0.24, "r2_obj": 0.5, "d_obj": 0.5}) == "一部だけ"


def test_adj_r2_keeps_binary_column():
    rng = np.random.default_rng(7)
    b = rng.integers(0, 2, 500).astype(float)
    y = pd.Series(2 * b + rng.normal(size=500))
    assert adj_r2(y, pd.DataFrame({"b": b}), pd.Series(1.0, index=y.index)) > 0.3


def test_defaults_use_sat_and_both_sets():
    rng = np.random.default_rng(8)
    n = 450
    d = pd.DataFrame({c: rng.normal(size=n) for c in dict.fromkeys(OBJ + SUBJ)})
    d["sat"] = d["v25"] + rng.normal(size=n)
    d["w"], d["country"] = 1.0, ["AA"] * 220 + ["BB"] * 230
    d.loc[0, "hours"] = np.nan
    assert len(complete(d)) == n - 1
    t = country_r2(d)
    assert list(t.index) == ["AA", "BB"] and t.loc["AA", "n"] == 219
    r = r2_set(complete(d))
    assert r["r2_subj"] > 0.3 and r["r2_obj"] < 0.05 and r["d_subj"] > 0.3
