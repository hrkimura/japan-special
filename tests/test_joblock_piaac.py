import numpy as np
import pandas as pd
import pytest

from scripts.joblock_piaac import PV, RANGES, RAW, missing_share, num, recode, usable_countries, yes


def _raw(n):
    return pd.DataFrame({c: [1.0] * n for c in RAW})


def test_num_and_yes_handle_csv_codes():
    s = pd.Series(["3", ".v", ".", "7", "1"])
    assert list(num(s, 1, 5).isna()) == [False, True, True, True, False]
    y = yes(pd.Series(["1", "2", ".d", "7"]))
    assert y[0] == 1 and y[1] == 0 and y.iloc[2:].isna().all()


def test_recode_filters_employees_and_codes_outcome():
    r = _raw(5)
    r["D2_Q13"] = [1, 3, 4, 5, 2]
    r.loc[4, "D2_Q04"] = 2          # 自営
    r.loc[3, "C2_D05"] = 2          # 失業
    o = recode(r, "JPN")
    assert list(o.index) == [0, 1, 2]
    assert list(o.dissat) == [0, 0, 1] and list(o.satisfied) == [1, 0, 0]
    assert (o.country == "JPN").all()


def test_recode_covariates():
    r = _raw(4)
    r["D2_Q13"] = [5, 6, 2, 1]
    r["H2_Q19a"] = [1, 2, 3, 7]
    r["D2_Q10_C"] = [2, 1, 3, 9]
    r["AGEG10LFS"] = [1, 2, 5, 9]
    r["D2_Q06a"] = [1, 2, 3, 6]
    r["D2_Q06b"] = [1, 2, 6, 1]
    r["H2_Q17"] = [2, 1, 9, 1]
    r["GENDER_R"] = [2, 1, 9, 2]
    r["H2_Q13b"] = [3, 4, 1, 2]
    r["D2_Q11_C"] = [0, 60, 96, 40]
    r["I2_Q05"] = [0, 10, 97, 5]
    r["READWORKC2_T1"] = [-1.5, 9996, 2.0, 9999]
    r[PV[:10]] = [[200.0] * 10, [300.0] * 10, [250.0] * 10, [np.nan] * 10]
    r[PV[10:]] = 100.0
    o = recode(r, "X")
    assert pd.isna(o.dissat[1]) and o.dissat[0] == 1
    assert list(o.over_skilled[:3]) == [1, 0, 0] and list(o.under_skilled[:3]) == [0, 0, 1]
    assert pd.isna(o.over_skilled[3])
    assert list(o.fixed_term[:3]) == [1, 0, 0] and pd.isna(o.fixed_term[3])
    assert (o.age25[0], o.age25[1], o.age55[2]) == (0, 1, 1) and o.age35[1] == 0 and pd.isna(o.age45[3])
    assert (o.pos_up[0], o.pos_down[1], o.pos_up[2], o.pos_down[2]) == (1, 1, 0, 0) and pd.isna(o.pos_up[3])
    assert list(o.task_changed[:2]) == [1, 0] and pd.isna(o.task_changed[2])
    assert list(o.repetitive[:2]) == [0, 1] and pd.isna(o.repetitive[2])
    assert list(o.female[:2]) == [1, 0] and pd.isna(o.female[2])
    assert o.H2_Q13b[0] == 3 and pd.isna(o.H2_Q13b[1])
    assert o.D2_Q11_C[0] == 0 and o.D2_Q11_C[1] == 60 and pd.isna(o.D2_Q11_C[2])
    assert o.I2_Q05[0] == 0 and o.I2_Q05[1] == 10 and pd.isna(o.I2_Q05[2])
    assert o.READWORKC2_T1[0] == -1.5 and pd.isna(o.READWORKC2_T1[1]) and pd.isna(o.READWORKC2_T1[3])
    assert o.skill[0] == pytest.approx(150) and o.skill[1] == pytest.approx(200)
    assert o.skill[3] == pytest.approx(100)
    assert o.manager[0] == 1


def test_ranges_cover_blocks():
    from scripts.joblock_piaac import BLOCKS, CHANGE
    o = recode(_raw(1), "X")
    for c in sum(BLOCKS.values(), []) + CHANGE + ["I2_Q05"]:
        assert c in o.columns, c
    assert set(RANGES) <= set(RAW)


def test_missing_share_and_usable():
    d = pd.DataFrame({"country": ["A"] * 5 + ["B"] * 5, "x": [1, np.nan, 1, 1, 1] + [np.nan, np.nan, 1, 1, 1],
                      "y": [1.0] * 10})
    m = missing_share(d, ["x", "y"])
    assert m.loc["A", "x"] == pytest.approx(0.2) and m.loc["B", "x"] == pytest.approx(0.4)
    assert usable_countries(d, ["x", "y"]) == ["A"]
    assert usable_countries(d, ["y"]) == ["A", "B"]


def test_recode_csv_strings_weights_and_bounds():
    r = _raw(4).astype(object)
    r["C2_D05"] = ["1", "1", ".n", "1"]
    r["D2_Q04"] = ["1", "1", "1", ".v"]
    r["SPFWT0"] = ["10.5", ".", "3", "4"]
    r["D2_Q13"] = ["4", "2", "1", "1"]
    r[PV[0]] = [".", "300", "1", "1"]
    r["H2_Q19a"] = ["4", "3", "1", "1"]
    r["D2_Q10_C"] = ["4", "2", "1", "1"]
    r["GENDER_R"] = ["3", "2", "1", "1"]
    r["AGEG10LFS"] = ["6", "3", "1", "1"]
    r["D2_Q06a"] = ["4", "2", "1", "1"]
    r["D2_Q06c"] = ["1", "2", "1", "1"]
    o = recode(r, "NOR")
    assert list(o.index) == [0, 1]
    assert o.w[0] == 10.5 and pd.isna(o.w[1])
    assert list(o.dissat) == [1, 0]
    assert o.skill[0] == pytest.approx(1.0) and o.skill[1] == pytest.approx((300 + 19) / 20)
    for c in ["over_skilled", "under_skilled", "fixed_term", "female", "age25", "age35", "pos_up", "pos_down"]:
        assert pd.isna(o[c][0]), c
    assert (o.under_skilled[1], o.fixed_term[1], o.female[1], o.age35[1], o.age25[1], o.pos_down[1]) == (1, 1, 1, 1, 0, 1)
    assert list(o.moved_unit) == [1, 0]
    assert list(o.satisfied) == [0, 1]


def test_age_bands():
    r = _raw(5)
    r["AGEG10LFS"] = [1, 2, 3, 4, 5]
    o = recode(r, "X")
    assert o[["age25", "age35", "age45", "age55"]].values.tolist() == [
        [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def test_usable_vars():
    from scripts.joblock_piaac import usable_vars
    rows = []
    for c, xs, ys, zs in [("J", [1, 1, 1, 1, 1], [np.nan] * 5, [1] * 5),
                          ("A", [1] * 5, [1] * 5, [np.nan, np.nan, 1, 1, 1]),
                          ("B", [1] * 5, [1] * 5, [1] * 5),
                          ("C", [1] * 5, [1] * 5, [1] * 5),
                          ("D", [np.nan, 1, 1, 1, 1], [1] * 5, [1] * 5)]:
        rows.append(pd.DataFrame({"country": c, "x": xs, "y": ys, "z": zs}))
    d = pd.concat(rows, ignore_index=True)
    assert usable_vars(d, ["x", "y", "z"], "J", ["A", "B", "C", "D"]) == ["x", "z"]
    d.loc[(d.country == "B") & (d.index % 5 < 2), "z"] = np.nan
    assert usable_vars(d, ["x", "y", "z"], "J", ["A", "B", "C", "D"]) == ["x"]
    assert usable_vars(d, ["x", "z"], "J", ["A", "B", "C", "D", "E", "F", "G", "H", "I"]) == ["x", "z"]


def test_health_range():
    r = _raw(3)
    r["I2_Q03"] = [1, 5, 7]
    o = recode(r, "X")
    assert o.I2_Q03[0] == 1 and o.I2_Q03[1] == 5 and pd.isna(o.I2_Q03[2])


def test_run_models_drops_missing_vars_and_labels_models():
    from scripts.joblock_piaac import run_models
    rng = np.random.default_rng(1)
    parts = []
    for c, shift in [("JPN", 1.5), ("AUT", 0.0), ("BEL", 0.2)]:
        n = 200
        x = rng.normal(shift, 1, n)
        parts.append(pd.DataFrame({"country": c, "w": 1.0, "x": x, "z": rng.normal(size=n) if c != "JPN" else np.nan,
                                   "dissat": (x + rng.normal(size=n) > 1).astype(float)}))
    d = pd.concat(parts, ignore_index=True)
    d["v"] = np.where(d.country == "JPN", 1.0, np.nan)
    out, lines = run_models(d, {"M": (["x", "z", "v"], {"bx": ["x"], "bz": ["z"], "bv": ["v"]})}, reps=5)
    assert any("除いた変数 ['z', 'v']" in l for l in lines)
    assert all(isinstance(l, str) for l in lines)
    assert {"est", "lo", "hi"} <= set(out.columns)
    assert out.loc["share1", "lo"] <= out.loc["share1", "hi"]
    out2, _ = run_models(d, {"M": (["x", "z", "v"], {"bx": ["x"], "bz": ["z"], "bv": ["v"]})}, reps=5)
    pd.testing.assert_frame_equal(out, out2)
    assert (out.model == "M").all() and "bx1" in out.index and "bz1" not in out.index
    assert out.loc["share1", "est"] == pytest.approx(out.loc["bx1", "est"])
    assert out.loc["n_jp", "est"] == 200


def test_work_group():
    from scripts.joblock_piaac import work_group
    d = pd.DataFrame({"fixed_term": [0, 0, 0, 1, np.nan, 0], "D2_Q07a": [4, 3, 6, 5, 4, np.nan]})
    g = work_group(d)
    assert list(g[:4]) == ["大企業・無期", "中小企業・無期", "大企業・無期", "有期"]
    assert pd.isna(g[4]) and pd.isna(g[5])


def test_excess_by_group():
    from scripts.joblock_piaac import excess_by_group
    d = pd.DataFrame({
        "country": ["J", "J", "J", "A", "A", "B", "B", "B", "B", "A"],
        "g":       ["x", "x", "y", "x", "y", "x", "x", "y", "y", np.nan],
        "w":       [1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "dissat":  [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]})
    e = excess_by_group(d, "g", "J", ["A", "B"])
    assert e.loc["x", "jp"] == pytest.approx(0.25)
    assert e.loc["x", "others"] == pytest.approx(0.5)      # A 1.0, B 0.0 を等しく
    assert e.loc["y", "others"] == pytest.approx(0.25)     # A 0.0, B 0.5
    assert e.loc["y", "diff"] == pytest.approx(0.75)
    assert list(e.index) == ["x", "y"]

