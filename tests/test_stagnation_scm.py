import numpy as np
import pandas as pd
import pytest

from scripts.stagnation_scm import (FIRST_YEAR, LAST_YEAR, estimate, outcome_matrix, outcomes_from_levels,
                                    placebo_rank, run_one)


def test_outcomes_from_levels():
    d = pd.DataFrame({"countrycode": ["A"], "year": [2000.0], "rgdpna": [100.0], "pop": [4.0], "wa": [2.0],
                      "emp": [5.0], "avh": [2.0]})
    o = outcomes_from_levels(d)
    assert np.isclose(o["Y/N"][0], np.log(25)) and np.isclose(o["Y/WA"][0], np.log(50))
    assert np.isclose(o["H/E"][0], np.log(2)) and np.isclose(o["Y/E"][0], np.log(20))
    assert np.isclose(o["Y/H"][0], np.log(10)) and o["year"].dtype.kind == "i" and o["countrycode"][0] == "A"


def _panel(units, f):
    years = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    rows = [{"countrycode": u, "year": y, "Y/N": f(u, y), "Y/WA": f(u, y), "Y/H": f(u, y)}
            for u in units for y in years]
    return pd.DataFrame(rows)


def test_outcome_matrix_is_zero_in_base_year_and_rejects_missing():
    o = _panel(["A", "B"], lambda u, y: 0.02 * (y - 1970) + (u == "B"))
    M = outcome_matrix(o, "Y/N", ["A", "B"], 1990)
    assert np.allclose(M.loc[1990], 0) and np.isclose(M.loc[2000, "B"], 0.2)
    o.loc[(o.countrycode == "B") & (o.year == 1980), "Y/N"] = np.nan
    with pytest.raises(ValueError, match="B"):
        outcome_matrix(o, "Y/N", ["A", "B"], 1990)


def test_placebo_rank_counts_ties_against_treated():
    assert placebo_rank({"J": 5.0, "a": 1.0, "b": 2.0}, "J") == 1
    assert placebo_rank({"J": 2.0, "a": 2.0, "b": 3.0}, "J") == 3


@pytest.mark.parametrize("method", ["SCM", "dSCM", "ASCM", "SDID"])
def test_estimate_recovers_effect(method):
    rng = np.random.default_rng(0)
    T0, T1, J = 21, 15, 12
    f = np.cumsum(rng.normal(0.02, 0.03, size=(T0 + T1, 2)), axis=0)
    Y0 = f @ rng.uniform(0, 1, size=(2, J)) + rng.normal(scale=0.002, size=(T0 + T1, J))
    y1 = Y0[:, :3] @ np.array([0.5, 0.3, 0.2])
    y1[T0:] -= 0.1
    gap, pre = estimate(method, y1, Y0, T0)
    assert pre < 0.01
    assert np.allclose(gap[T0:], -0.1, atol=0.03)


def test_run_one_finds_treated_effect_and_ranks_it_first():
    rng = np.random.default_rng(1)
    units = ["JPN"] + [f"D{i}" for i in range(12)]
    years = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    f = np.cumsum(rng.normal(0.02, 0.03, size=(len(years), 2)), axis=0)
    load = {u: rng.uniform(0, 1, 2) for u in units}
    load["JPN"] = 0.5 * load["D0"] + 0.5 * load["D1"]
    noise = {u: rng.normal(scale=0.003, size=len(years)) for u in units}

    def val(u, y):
        i = y - FIRST_YEAR
        return f[i] @ load[u] + noise[u][i] - (0.2 if (u == "JPN" and y >= 1991) else 0)
    o = _panel(units, val)
    s, gaps = run_one(o, "Y/N", "SCM", units[1:], 1991)
    assert np.isclose(s["gap_last"], -0.2, atol=0.03)
    assert s["rank"] == 1 and s["n_units"] == 13 and np.isclose(s["p"], 1 / 13)
    assert set(gaps.unit) == set(units)


def _sim(effect_unit, seed=1, n=12):
    rng = np.random.default_rng(seed)
    units = ["JPN"] + [f"D{i}" for i in range(n)]
    years = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    f = np.cumsum(rng.normal(0.02, 0.03, size=(len(years), 2)), axis=0)
    load = {u: rng.uniform(0, 1, 2) for u in units}
    load["JPN"] = 0.5 * load["D0"] + 0.5 * load["D1"]
    noise = {u: rng.normal(scale=0.003, size=len(years)) for u in units}

    def val(u, y):
        i = y - FIRST_YEAR
        return f[i] @ load[u] + noise[u][i] - (0.2 if (u == effect_unit and y >= 1991) else 0)
    return _panel(units, val), units


def test_run_one_timing_and_summary_fields():
    o, units = _sim("JPN")
    s, gaps = run_one(o, "Y/N", "SCM", units[1:], 1991)
    assert set(s) == {"outcome", "method", "treat_year", "n_donors", "pre_rmspe", "gap_last", "gap_mean_post",
                      "rank", "n_units", "p"}
    assert s["pre_rmspe"] < 0.01 and s["n_donors"] == 12
    jp = gaps[gaps.unit == "JPN"].set_index("year").gap
    assert abs(jp.loc[1990]) < 0.02 and np.isclose(jp.loc[1991], -0.2, atol=0.03)
    assert np.isclose(s["gap_mean_post"], -0.2, atol=0.03)
    # 置換の推論では日本をドナーに入れない: 入れると日本の落ち込みが他国の正の差として現れる
    for u in units[1:]:
        g = gaps[gaps.unit == u].set_index("year").gap
        assert abs(g.loc[1991:].mean() - g.loc[:1990].mean()) < 0.1


def test_run_one_rank_when_another_unit_is_treated():
    o, units = _sim("D5")
    s, _ = run_one(o, "Y/N", "SCM", units[1:], 1991)
    assert s["rank"] >= 2


def test_estimate_dscm_differs_from_scm_under_level_shift():
    rng = np.random.default_rng(2)
    T0, T1, J = 21, 10, 12
    f = np.cumsum(rng.normal(0.02, 0.03, size=(T0 + T1, 2)), axis=0)
    Y0 = f @ rng.uniform(0, 1, size=(2, J))
    y1 = Y0[:, :2] @ np.array([0.5, 0.5]) + 1.0
    _, pre_d = estimate("dSCM", y1, Y0, T0)
    _, pre_s = estimate("SCM", y1, Y0, T0)
    assert pre_d < 0.01 < pre_s
    with pytest.raises(ValueError):
        estimate("XYZ", y1, Y0, T0)
