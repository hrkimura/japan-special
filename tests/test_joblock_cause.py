import numpy as np
import pandas as pd
import pytest

from scripts.joblock_cause import (IMPORTANCE, LIKERT5, STYLE_ITEMS, country_weights, job_vars, oaxaca,
                                   std_diff)


def _raw(n=3):
    cols = list(LIKERT5) + IMPORTANCE + ["v1", "v2", "v17", "v18", "v95", "v96", "v40", "v41", "v34", "v36",
                                         "v37", "v35", "WRKHRS", "V16", "WRKSUP", "TYPORG2"]
    return pd.DataFrame({c: [1] * n for c in cols})


def test_job_vars_recodes_and_missing():
    r = _raw(3)
    r.loc[0, ["v22", "v40", "v41", "v34", "v36", "v37", "v35", "WRKHRS", "V16", "WRKSUP", "TYPORG2"]] = \
        [5, 4, 2, 3, 3, 4, 2, 96, 2, 2, 2]
    r.loc[1, ["v22", "v40", "v41", "v34", "v36", "v37", "v35", "WRKHRS", "V16", "WRKSUP", "TYPORG2"]] = \
        [8, 5, 8, 8, 0, 8, 3, 98, 8, 8, 8]
    r.loc[2, ["v35", "WRKHRS"]] = [9, 0]
    o = job_vars(r)
    a, b, c = o.iloc[0], o.iloc[1], o.iloc[2]
    assert (a.v22, a.v40, a.v41, a.v34, a.v36, a.v37, a.hours, a.harass, a.sup, a.public) == (5, 4, 0, 3, 3, 4, 96, 0, 0, 0)
    assert (a.sched_change, a.sched_short) == (1, 0)
    assert (b.sched_change, b.sched_short) == (0, 1)
    for k in ["v22", "v40", "v41", "v34", "v36", "v37", "hours", "harass", "sup", "public"]:
        assert pd.isna(b[k]), k
    assert pd.isna(c.sched_change) and pd.isna(c.sched_short) and pd.isna(c.hours)
    assert (c.v41, c.harass, c.sup, c.public, c.v40, c.v34) == (1, 1, 1, 1, 1, 1)


def test_style_indices():
    r = _raw(3)
    r[STYLE_ITEMS] = 3
    r.loc[0, STYLE_ITEMS[:5]] = [1, 5, 5, 2, 4]          # 15問中 両端3、真ん中10
    r.loc[1, STYLE_ITEMS] = 8
    r.loc[1, STYLE_ITEMS[:5]] = [1, 3, 3, 3, 3]           # 有効5問: 両端1、真ん中4
    r.loc[2, STYLE_ITEMS] = 9
    r.loc[2, STYLE_ITEMS[:4]] = [1, 1, 1, 1]              # 有効4問 → 欠測
    o = job_vars(r)
    assert len(STYLE_ITEMS) == 15
    assert o.ers[0] == pytest.approx(3 / 15) and o.mrs[0] == pytest.approx(10 / 15)
    assert o.ers[1] == pytest.approx(1 / 5) and o.mrs[1] == pytest.approx(4 / 5)
    assert pd.isna(o.ers[2]) and pd.isna(o.mrs[2])


def test_country_weights():
    g = pd.DataFrame({"country": ["A", "A", "B"], "w": [1.0, 3.0, 2.0]})
    assert list(country_weights(g)) == pytest.approx([0.25, 0.75, 1.0])


def _group(country, x, intercept, slope, z=None):
    x = np.asarray(x, float)
    z = np.zeros_like(x) if z is None else np.asarray(z, float)
    return pd.DataFrame({"country": country, "x": x, "z": z, "w": 1.0,
                         "y": intercept + slope * x + 0.5 * z})


def test_oaxaca_exact_decomposition():
    # 比較群: 2か国、切片だけ違い、傾き0.1。日本: 傾き0.3。
    us = _group("US", [0, 1, 2, 3], 0.0, 0.1, z=[0, 1, 0, 1])
    de = _group("DE", [2, 3, 4, 5], 1.0, 0.1, z=[1, 0, 1, 0])
    jp = _group("JP", [4, 5, 6, 7, 8], 0.2, 0.3, z=[1, 1, 1, 0, 0])
    d = pd.concat([us, de, jp], ignore_index=True)
    r = oaxaca(d, "y", ["x", "z"], {"X": ["x"], "Z": ["z"]}, others=["US", "DE"])
    mo_x, mj_x = (1.5 + 3.5) / 2, 6.0
    mo_z, mj_z = 0.5, 0.6
    mo_y = ((0 + 0.1 * 1.5 + 0.25) + (1 + 0.1 * 3.5 + 0.25)) / 2
    mj_y = 0.2 + 0.3 * 6 + 0.5 * 0.6
    gap = mo_y - mj_y
    assert r["gap"] == pytest.approx(gap) and r["n_jp"] == 5 and r["n_oth"] == 8
    assert r["X1"] == pytest.approx((mo_x - mj_x) * 0.1 / gap)
    assert r["X2"] == pytest.approx((mo_x - mj_x) * 0.3 / gap)
    assert r["Z1"] == pytest.approx((mo_z - mj_z) * 0.5 / gap)
    assert r["share1"] == pytest.approx(r["X1"] + r["Z1"])
    assert r["share2"] == pytest.approx(r["X2"] + r["Z2"])


def test_oaxaca_country_weights_and_missing():
    us = _group("US", [0, 1, 2, 3], 0.0, 0.2)
    us["w"] = [1.0, 1.0, 1.0, 5.0]
    de = _group("DE", [0, 1, 2, 3, 4, 5, 6, 7], 0.0, 0.2)
    jp = _group("JP", [0, 1, 2, 9], 0.0, 0.2)
    jp.loc[3, "y"] = np.nan
    d = pd.concat([us, de, jp], ignore_index=True)
    r = oaxaca(d, "y", ["x"], {"X": ["x"]}, others=["US", "DE"])
    mo = ((0 + 1 + 2 + 15) / 8 + 3.5) / 2
    assert r["n_jp"] == 3
    assert r["gap"] == pytest.approx(0.2 * (mo - 1.0))  # 日本の平均は欠測を除いた (0+1+2)/3
    assert r["share1"] == pytest.approx(1.0) and r["share2"] == pytest.approx(1.0)


def test_std_diff():
    d = pd.DataFrame({"country": ["US", "US", "DE", "DE", "JP", "JP"], "x": [0.0, 2.0, 2.0, 4.0, 5.0, 7.0],
                      "w": [1.0, 1.0, 1.0, 1.0, 1.0, 3.0]})
    s = std_diff(d, ["x"], others=["US", "DE"])
    # 比較群の平均2、分散 ((4+0)+(0+4))/4 = 2
    assert s.loc["x", "others"] == pytest.approx(2.0) and s.loc["x", "jp"] == pytest.approx(6.5)
    assert s.loc["x", "std_diff"] == pytest.approx(4.5 / np.sqrt(2))


def test_job_vars_keeps_lowest_valid_code():
    o = job_vars(_raw(1)).iloc[0]
    for k in list(LIKERT5) + ["v34", "v36", "v37", "hours"]:
        assert o[k] == 1, k
    assert (o.sched_change, o.sched_short) == (0, 0)
    assert o.ers == 1 and o.mrs == 0


def test_oaxaca_uses_weights_in_slopes():
    us = pd.DataFrame({"country": "US", "x": [0.0, 1, 2, 3], "w": 1.0})
    us["y"] = us.x ** 2
    jp = pd.DataFrame({"country": "JP", "x": [0.0, 1, 2, 3], "w": [1.0, 1, 1, 20]})
    jp["y"] = jp.x ** 2 + 1
    d = pd.concat([us, jp], ignore_index=True)
    r1 = oaxaca(d, "y", ["x"], {"X": ["x"]}, others=["US"])
    r0 = oaxaca(d.assign(w=1.0), "y", ["x"], {"X": ["x"]}, others=["US"])
    assert r1["share2"] != pytest.approx(r0["share2"])
    # 日本の重み付き傾き: 重み付き最小二乗の手計算
    w = np.array([1, 1, 1, 20.0]); x = np.array([0, 1, 2, 3.0]); y = x ** 2 + 1
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    b = np.sum(w * (x - mx) * (y - my)) / np.sum(w * (x - mx) ** 2)
    assert r1["X2"] == pytest.approx((1.5 - mx) * b / r1["gap"])
