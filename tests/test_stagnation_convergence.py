import numpy as np
import pandas as pd
import pytest

from scripts.stagnation_convergence import LEVEL_YEAR, convergence, levels_from_pwt


def test_levels_anchor_to_rgdpo_in_level_year_and_keep_growth():
    d = pd.DataFrame({"countrycode": ["A", "A"], "year": [2000, LEVEL_YEAR], "rgdpna": [50.0, 100.0],
                      "rgdpo": [999.0, 300.0], "pop": [2.0, 2.0], "emp": [1.0, 1.0], "avh": [10.0, 10.0],
                      "wa": [2e6, 2e6]})
    lv = levels_from_pwt(d).set_index("year")
    assert np.isclose(lv.loc[LEVEL_YEAR, "Y/N"], np.log(150))
    assert np.isclose(lv.loc[LEVEL_YEAR, "Y/WA"], np.log(150))
    assert np.isclose(lv.loc[LEVEL_YEAR, "Y/H"], np.log(30))
    assert np.isclose(lv.loc[LEVEL_YEAR, "Y/N"] - lv.loc[2000, "Y/N"], np.log(2))
    assert list(lv.columns) == ["countrycode", "Y/N", "Y/WA", "Y/H"]


def _lv(rel, growth):
    rows = []
    for u in rel:
        # 米国の水準は0でない(米国比は差で決まることを確かめるため、全体に10を足す)
        rows.append({"countrycode": u, "year": 1990, "Y/N": 10 + rel[u]})
        rows.append({"countrycode": u, "year": 2019, "Y/N": 10 + rel[u] + growth[u]})
    return pd.DataFrame(rows)


def test_convergence_exact_line_gives_zero_donor_residuals_and_japan_gap():
    rng = np.random.default_rng(0)
    units = ["USA"] + [f"D{i}" for i in range(8)]
    rel = {u: (0.0 if u == "USA" else rng.uniform(-1, 0)) for u in units}
    growth = {u: 0.5 - 0.8 * rel[u] for u in units}
    rel["JPN"], growth["JPN"] = -0.3, 0.5 - 0.8 * -0.3 - 0.4
    c = convergence(_lv(rel, growth), "Y/N", ["JPN"] + units, 1990, 2019)
    assert np.allclose(c.drop("JPN").resid, 0, atol=1e-9)
    assert np.isclose(c.loc["JPN", "resid"], -0.4) and np.isclose(c.loc["JPN", "slope"], -0.8)
    assert np.isclose(c.loc["JPN", "rel_us"], -0.3) and c.loc["JPN", "rank_low"] == 1


def test_convergence_excludes_treated_and_uses_leave_one_out():
    units = ["USA", "A", "B", "C", "D"]
    rel = {"USA": 0.0, "A": -0.2, "B": -0.4, "C": -0.6, "D": -0.8, "JPN": -0.5}
    growth = {"USA": 0.0, "A": 0.2, "B": 0.4, "C": 0.6, "D": 1.8, "JPN": 100.0}
    c = convergence(_lv(rel, growth), "Y/N", ["JPN"] + units, 1990, 2019)
    # 日本の極端な伸びが回帰に入っていれば傾きが大きく変わる
    b_all, a_all = np.polyfit([0, -0.2, -0.4, -0.6, -0.8], [0, 0.2, 0.4, 0.6, 1.8], 1)
    assert np.isclose(c.loc["JPN", "pred"], a_all + b_all * -0.5)
    b_loo, a_loo = np.polyfit([0, -0.2, -0.4, -0.6], [0, 0.2, 0.4, 0.6], 1)
    assert np.isclose(c.loc["D", "resid"], 1.8 - (a_loo + b_loo * -0.8))
    assert c.loc["JPN", "rank_low"] == 6 and c["rank_low"].dtype.kind == "i"
    assert np.isclose(c.loc["JPN", "growth"], 100.0)
