import numpy as np
import pandas as pd
import pytest

from scripts.joblock import (CELLS, bootstrap, cell_means, cell_of, cell_shares, country_table,
                             decompose, fit_interaction, fit_pooled, judge, prepare, rank_desc,
                             resample_within, wmean)

LABELS = {392: "JP-Japan", 840: "US-United States", 276: "DE-Germany"}


def _raw(rows):
    cols = ["country", "WORK", "EMPREL", "AGE", "WEIGHT", "v45", "v44", "v50", "v51", "v47",
            "SEX", "DEGREE"]
    return pd.DataFrame(rows, columns=cols)


def test_prepare_filters_and_recodes():
    raw = _raw([
        (392, 1, 1, 30, 1.0, 1, 5, 4, 2, 1, 2, 5),   # 同意、不満、難しい
        (392, 1, 1, 19, 1.0, 1, 1, 1, 1, 1, 1, 3),   # 年齢で除外
        (392, 1, 1, 64, 1.0, 3, 4, 3, 3, 3, 1, 3),   # 境界の年齢は残す
        (392, 1, 2, 40, 1.0, 1, 1, 1, 1, 1, 1, 3),   # 自営で除外
        (392, 2, 1, 40, 1.0, 1, 1, 1, 1, 1, 1, 3),   # 働いていない
        (840, 1, 1, 20, 2.0, 8, 9, 0, 8, 9, 9, 9),   # 全て欠測
        (840, 1, 1, 65, 1.0, 1, 1, 1, 1, 1, 1, 3),   # 年齢で除外
    ])
    d = prepare(raw, LABELS)
    assert list(d.country) == ["JP", "JP", "US"]
    a, b, c = d.iloc[0], d.iloc[1], d.iloc[2]
    assert (a.effort, a.effort_agree, a.effort_mid) == (5, 1, 0)
    assert (a.sat, a.dissat, a.hard, a.trapped, a.search, a.stay, a.female) == (3, 1, 1, 1, 1, 1, 1)
    assert a.cell == "dis_hard" and a.degree == 5 and a.age == 30
    assert (b.effort, b.effort_mid, b.effort_agree, b.dissat, b.hard, b.trapped) == (3, 1, 0, 0, 0, 0)
    assert (b.search, b.stay, b.female, b.sat) == (0, 0, 0, 4)
    assert b.cell == "sat_easy"
    for k in ["effort", "effort_agree", "effort_mid", "sat", "dissat", "hard", "trapped",
              "search", "stay", "female", "degree", "cell", "v50"]:
        assert pd.isna(c[k]), k
    assert c.w == 2.0


def test_prepare_boundaries_of_codes():
    raw = _raw([
        (392, 1, 1, 30, 1.0, 2, 4, 3, 2, 2, 1, 6),
        (392, 1, 1, 30, 1.0, 5, 7, 5, 4, 5, 1, 0),
        (392, 1, 1, 30, 1.0, 4, 1, 1, 3, 3, 1, 9),
    ])
    d = prepare(raw, LABELS)
    assert list(d.effort_agree) == [1, 0, 0]
    assert list(d.dissat) == [0, 1, 0]
    assert list(d.hard) == [0, 1, 0]
    assert list(d.search) == [1, 0, 0]
    assert list(d.stay) == [1, 0, 0]
    assert list(d.sat) == [4, 1, 7]
    assert list(d.effort) == [4, 1, 2]
    assert d.degree.iloc[0] == 6 and d.degree.iloc[1] == 0 and pd.isna(d.degree.iloc[2])


def test_cell_of_and_missing():
    c = cell_of(pd.Series([1, 1, 0, 0, np.nan, 1.0]), pd.Series([1, 0, 1, 0, 1, np.nan]))
    assert list(c[:4]) == ["dis_hard", "dis_easy", "sat_hard", "sat_easy"]
    assert c.iloc[4:].isna().all()


def test_wmean_and_rank():
    assert wmean(pd.Series([1.0, 3.0, np.nan]), pd.Series([3.0, 1.0, 5.0])) == pytest.approx(1.5)
    assert np.isnan(wmean(pd.Series([np.nan]), pd.Series([1.0])))
    s = pd.Series({"A": 3.0, "B": 1.0, "C": 3.0, "D": 0.5})
    assert rank_desc(s, "B") == 3 and rank_desc(s, "A") == 1.5 and rank_desc(s, "D") == 4


def _cells_df(country, spec):
    """spec: [(cell, y, w), ...]"""
    return pd.DataFrame({"country": country, "cell": [s[0] for s in spec],
                         "y": [s[1] for s in spec], "w": [s[2] for s in spec]})


def test_cell_shares_means():
    g = _cells_df("JP", [("dis_hard", 1.0, 3.0), ("sat_easy", 4.0, 1.0), ("sat_easy", 2.0, 1.0), (None, 9.0, 5.0)])
    p = cell_shares(g, CELLS)
    assert list(p) == pytest.approx([0.4, 0, 0, 0.6])
    m = cell_means(g, "y", CELLS)
    assert m["dis_hard"] == 1.0 and m["sat_easy"] == pytest.approx(3.0) and np.isnan(m["dis_easy"])


def test_country_table():
    d = pd.DataFrame({"country": ["A", "A", "B"], "x": [1.0, 3.0, 5.0], "w": [1.0, 3.0, 1.0]})
    t = country_table(d, ["x"])
    assert t.loc["A", "x"] == pytest.approx(2.5) and t.loc["B", "n"] == 1


def test_decompose_full_and_none():
    # 日本と他国でセルごとの平均が同じで、構成だけが違う → 方向1・2とも全て説明
    jp = _cells_df("JP", [("dis_hard", 1.0, 1), ("sat_easy", 3.0, 1)])
    us = _cells_df("US", [("dis_hard", 1.0, 1), ("sat_easy", 3.0, 3)])
    de = _cells_df("DE", [("dis_hard", 1.0, 1), ("sat_easy", 3.0, 1), ("sat_easy", 3.0, 2)])
    d = pd.concat([jp, us, de])
    r = decompose(d, "y", CELLS, others=["US", "DE", "XX"])
    assert r["jp"] == 2.0 and r["others"] == pytest.approx(2.5) and r["gap"] == pytest.approx(0.5)
    assert r["share1"] == pytest.approx(1.0) and r["share2"] == pytest.approx(1.0)
    # 構成は同じで、セルの平均だけが違う → 説明割合0
    jp2 = _cells_df("JP", [("dis_hard", 1.0, 1), ("sat_easy", 2.0, 1)])
    us2 = _cells_df("US", [("dis_hard", 2.0, 1), ("sat_easy", 3.0, 1)])
    r2 = decompose(pd.concat([jp2, us2]), "y", CELLS, others=["US"])
    assert r2["share1"] == pytest.approx(0.0) and r2["share2"] == pytest.approx(0.0)


def test_decompose_asymmetric_directions():
    jp = _cells_df("JP", [("dis_hard", 1.0, 1), ("sat_easy", 2.0, 1)])          # 平均1.5
    us = _cells_df("US", [("dis_hard", 2.0, 1), ("sat_easy", 4.0, 3)])          # 平均3.5
    r = decompose(pd.concat([jp, us]), "y", CELLS, others=["US"])
    assert r["cf1"] == pytest.approx(0.25 * 1 + 0.75 * 2)                        # 1.75
    assert r["share1"] == pytest.approx(0.25 / 2.0)
    assert r["cf2"] == pytest.approx(0.5 * 2 + 0.5 * 4)                          # 3.0
    assert r["share2"] == pytest.approx(0.5 / 2.0)


def test_decompose_ignores_rows_missing_y_or_cell():
    jp = _cells_df("JP", [("dis_hard", 1.0, 1), ("sat_easy", 3.0, 1), ("sat_easy", np.nan, 9), (None, 100.0, 9)])
    us = _cells_df("US", [("dis_hard", 1.0, 1), ("sat_easy", 3.0, 3)])
    r = decompose(pd.concat([jp, us]), "y", CELLS, others=["US"])
    assert r["jp"] == 2.0 and r["share1"] == pytest.approx(1.0)


def test_resample_within_keeps_country_sizes():
    d = pd.DataFrame({"country": ["A"] * 5 + ["B"] * 2, "x": range(7)})
    r = resample_within(d, np.random.default_rng(1))
    assert r.country.value_counts().to_dict() == {"A": 5, "B": 2}
    assert set(r[r.country == "B"].x) <= {5, 6}
    b = bootstrap(d, lambda x: {"m": x.x.mean()}, 3, seed=2)
    assert len(b) == 3 and b.equals(bootstrap(d, lambda x: {"m": x.x.mean()}, 3, seed=2))


def _sim(n, beta_int, seed, country="JP"):
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"country": country, "dissat": rng.integers(0, 2, n).astype(float),
                      "hard": rng.integers(0, 2, n).astype(float), "female": rng.integers(0, 2, n).astype(float),
                      "age": rng.uniform(20, 64, n), "degree": rng.integers(0, 7, n).astype(float),
                      "w": rng.uniform(0.5, 2, n)})
    g["effort"] = 3 - 0.5 * g.dissat + 0.2 * g.hard + beta_int * g.dissat * g.hard + 0.1 * g.degree \
        + rng.normal(0, 0.1, n)
    return g


def test_fit_interaction_recovers_coefficients():
    r = fit_interaction(_sim(2000, -0.4, 0))
    assert r["coef"] == pytest.approx(-0.4, abs=0.03) and r["lo"] < -0.4 < r["hi"]
    assert r["hard"] == pytest.approx(0.2, abs=0.03) and r["dissat"] == pytest.approx(-0.5, abs=0.03)
    assert r["n"] == 2000


def test_fit_interaction_drops_missing():
    g = _sim(300, 0.0, 1)
    g.loc[g.index[:10], "degree"] = np.nan
    g.loc[g.index[10:15], "effort"] = np.nan
    assert fit_interaction(g)["n"] == 285


def test_fit_pooled_with_country_effects():
    a = _sim(800, -0.3, 2, "US")
    b = _sim(800, -0.3, 3, "DE")
    b["effort"] += 1.0
    c = _sim(800, 5.0, 4, "JP")
    r = fit_pooled(pd.concat([a, b, c], ignore_index=True), ["US", "DE"])
    assert r["coef"] == pytest.approx(-0.3, abs=0.03) and r["n"] == 1600
    assert r["hard"] == pytest.approx(0.2, abs=0.03) and r["dissat"] == pytest.approx(-0.5, abs=0.03)
    assert r["lo"] < r["coef"] < r["hi"]


def test_judge():
    assert judge(9, 37, -0.1, -0.3, 0.4, 0.34) == "支持"
    assert judge(9.25, 37, -0.1, -0.3, 1 / 3, 1 / 3) == "支持"
    assert judge(10, 37, -0.1, -0.3, 0.4, 0.4) == "一部だけ支持"
    assert judge(9, 37, 0.01, -0.3, 0.4, 0.4) == "一部だけ支持"
    assert judge(9, 37, -0.1, -0.3, 0.4, 0.3) == "一部だけ支持"
    assert judge(19, 37, -0.1, -0.3, 0.4, 0.4) == "不支持"
    assert judge(18.5, 37, -0.1, -0.3, 0.4, 0.4) == "一部だけ支持"
    assert judge(5, 37, -0.1, -0.3, 0.09, 0.09) == "不支持"
    assert judge(5, 37, -0.1, -0.3, 0.1, 0.09) == "一部だけ支持"


def test_prepare_cant_choose_and_partial_missing():
    raw = _raw([
        (392, 1, 1, 30, 1.0, 1, 8, 2, 1, 1, 1, 3),   # 満足度が「選べない」
        (392, 1, 1, 30, 1.0, 1, 6, 8, 1, 1, 1, 3),   # 不満だが v50 が「選べない」
    ])
    d = prepare(raw, LABELS)
    assert pd.isna(d.sat.iloc[0]) and pd.isna(d.dissat.iloc[0]) and pd.isna(d.trapped.iloc[0])
    assert d.v50.iloc[0] == 2 and d.hard.iloc[0] == 0
    assert d.search.iloc[0] == 1
    assert d.dissat.iloc[1] == 1 and pd.isna(d.trapped.iloc[1]) and pd.isna(d.cell.iloc[1])


def test_decompose_two_others_other_column_and_missing_cell():
    jp = _cells_df("JP", [("dis_hard", 1.0, 1), ("sat_easy", 3.0, 1)])
    us = _cells_df("US", [("dis_hard", 2.0, 1), ("sat_easy", 6.0, 1), ("dis_easy", 4.0, 2)])
    de = _cells_df("DE", [("dis_hard", 4.0, 1), ("sat_easy", 8.0, 3)])
    d = pd.concat([jp, us, de]).rename(columns={"cell": "k"})
    r = decompose(d, "y", CELLS, others=["US", "DE"], col="k")
    # 他国のセル平均の平均: dis_hard 3, sat_easy 7(dis_easy は US だけ 4)。国平均 US 4, DE 7
    assert r["others"] == pytest.approx(5.5)
    assert r["cf2"] == pytest.approx(0.5 * 3 + 0.5 * 7)
    assert r["share2"] == pytest.approx(0.5 / 3.5)


def test_resample_within_single_row_group():
    d = pd.DataFrame({"country": ["A", "B", "B"], "x": [7, 1, 2]})
    r = resample_within(d, np.random.default_rng(0))
    assert list(r[r.country == "A"].x) == [7]


def test_fit_interaction_uses_weights():
    g = _sim(400, 0.0, 5)
    g["w"] = np.where(g.dissat * g.hard == 1, 10.0, 1.0)
    g.loc[(g.dissat * g.hard == 1).values, "effort"] += np.where(np.arange(((g.dissat * g.hard) == 1).sum()) % 2 == 0, 1.0, 0.0)
    g2 = g.copy()
    hi = (g2.dissat * g2.hard == 1) & (g2.effort > g2.effort.median())
    g2.loc[hi, "w"] = 50.0
    assert fit_interaction(g2)["coef"] > fit_interaction(g2.assign(w=1.0))["coef"] + 0.05


def test_fit_interaction_controls_age_squared():
    g = _sim(3000, -0.4, 6)
    g["hard"] = (g.age > 45).astype(float) * (np.random.default_rng(7).uniform(size=len(g)) < 0.8)
    g["effort"] = 3 - 0.5 * g.dissat - 0.4 * g.dissat * g.hard + 0.002 * (g.age - 42) ** 2 \
        + np.random.default_rng(8).normal(0, 0.05, len(g))
    r = fit_interaction(g)
    assert r["coef"] == pytest.approx(-0.4, abs=0.02) and r["hard"] == pytest.approx(0.0, abs=0.02)


def test_fit_pooled_drops_missing_and_uses_weights():
    a = _sim(500, -0.3, 9, "US")
    b = _sim(500, -0.3, 10, "DE")
    a.loc[a.index[:7], "effort"] = np.nan
    b.loc[b.index[:3], "degree"] = np.nan
    d = pd.concat([a, b], ignore_index=True)
    r = fit_pooled(d, ["US", "DE"])
    assert r["n"] == 990
    hi = (d.dissat * d.hard == 1) & (d.effort > d.effort.median())
    d2 = d.assign(w=np.where(hi, 50.0, 1.0))
    assert fit_pooled(d2, ["US", "DE"])["coef"] > r["coef"] + 0.05


def test_judge_more_boundaries():
    assert judge(5, 37, -0.1, -0.3, 0.09, 0.1) == "一部だけ支持"
    assert judge(5, 37, -0.1, -0.3, 0.05, 0.5) == "一部だけ支持"
    assert judge(5, 37, 0.0, -0.3, 0.5, 0.5) == "一部だけ支持"


def test_prepare_denmark_age_bands():
    raw = _raw([(208, 1, 1, 0, 1.0, 1, 1, 1, 1, 1, 1, 3)] * 3 + [(392, 1, 1, 30, 1.0, 1, 1, 1, 1, 1, 1, 3)])
    raw["DK_AGE"] = [22, 70, 61, 0]
    d = prepare(raw, LABELS | {208: "DK-Denmark"})
    assert list(d.country) == ["DK", "DK", "JP"] and list(d.age) == [22, 61, 30]
