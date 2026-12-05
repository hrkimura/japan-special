import numpy as np
import pandas as pd

from scripts.stagnation_hours_reforms import donors_for, offset_shares, verdict


def test_donors_exclude_reform_countries():
    d = donors_for({"FRA": 2000, "PRT": 1997, "JPN": 1989})
    assert "FRA" not in d and "PRT" not in d and "JPN" not in d and len(d) == 13


def _summary(rows):
    return pd.DataFrame([{"country": c, "method": m, "outcome": o, "pre_rmspe": f, "gap_h": g}
                         for c, m, o, f, g in rows])


def test_offset_shares_and_fit_filter():
    s = _summary([("A", "SCM", "H/E", 0.01, -0.1), ("A", "SCM", "Y/E", 0.02, -0.02),
                  ("A", "dSCM", "H/E", 0.01, -0.1), ("A", "dSCM", "Y/E", 0.05, -0.09)])
    sh = offset_shares(s).set_index("method")
    assert np.isclose(sh.loc["SCM", "offset"], 0.8) and bool(sh.loc["SCM", "fit_ok"])
    assert not bool(sh.loc["dSCM", "fit_ok"]) and np.isclose(sh.loc["dSCM", "gap_ye"], -0.09)
    assert verdict(sh.reset_index()) == "大部分が補われた"


def test_offset_fit_boundary_and_zero_hours():
    s = _summary([("A", "SCM", "H/E", 0.03, 0.0), ("A", "SCM", "Y/E", 0.03, 0.1)])
    sh = offset_shares(s)
    assert bool(sh.fit_ok[0]) and np.isnan(sh.offset[0])


def test_verdict_cases():
    mk = lambda xs: pd.DataFrame({"fit_ok": [True] * len(xs), "offset": xs})
    assert verdict(mk([0.2, 0.4])) == "大部分が生産の減少になった"
    assert verdict(mk([0.2, 0.9])) == "決めきれない"
    assert verdict(pd.DataFrame({"fit_ok": [False], "offset": [0.9]})) == "当てはまりの基準を満たす手法がない"
    assert verdict(mk([0.5, 0.9])) == "決めきれない"


def test_hours_reduced_requires_majority_of_fitting_methods():
    from scripts.stagnation_hours_reforms import hours_reduced
    s = pd.DataFrame([{"country": "A", "outcome": "H/E", "pre_rmspe": 0.01, "gap_h": -0.08, "rank": 1},
                      {"country": "A", "outcome": "H/E", "pre_rmspe": 0.01, "gap_h": -0.08, "rank": 2},
                      {"country": "A", "outcome": "H/E", "pre_rmspe": 0.05, "gap_h": 0.0, "rank": 14},
                      {"country": "A", "outcome": "Y/E", "pre_rmspe": 0.01, "gap_h": 0.0, "rank": 14},
                      {"country": "B", "outcome": "H/E", "pre_rmspe": 0.01, "gap_h": -0.02, "rank": 1},
                      {"country": "B", "outcome": "H/E", "pre_rmspe": 0.01, "gap_h": -0.08, "rank": 4},
                      {"country": "C", "outcome": "H/E", "pre_rmspe": 0.04, "gap_h": -0.08, "rank": 1},
                      {"country": "D", "outcome": "H/E", "pre_rmspe": 0.03, "gap_h": -0.03, "rank": 3},
                      {"country": "D", "outcome": "H/E", "pre_rmspe": 0.01, "gap_h": -0.01, "rank": 9}])
    assert hours_reduced(s, "A") and not hours_reduced(s, "B") and not hours_reduced(s, "C")
    assert not hours_reduced(s, "D")
    assert verdict(pd.DataFrame({"fit_ok": [True], "offset": [0.9]}), reduced=False).startswith("労働時間の減少を確認できない")


def test_hours_reduced_boundaries():
    from scripts.stagnation_hours_reforms import hours_reduced
    row = lambda f, g, r: pd.DataFrame([{"country": "A", "outcome": "H/E", "pre_rmspe": f, "gap_h": g, "rank": r}])
    assert hours_reduced(row(0.03, -0.03, 3), "A")
    assert not hours_reduced(row(0.01, 0.02, 1), "A")
    assert not hours_reduced(row(0.01, -0.05, 4), "A")


def test_offset_columns_and_verdict_boundary():
    s = _summary([("A", "SCM", "H/E", 0.01, -0.1), ("A", "SCM", "Y/E", 0.01, -0.05)])
    sh = offset_shares(s)
    assert {"country", "method", "fit_ok", "gap_hours", "gap_ye", "offset"} <= set(sh.columns)
    assert sh.country[0] == "A" and np.isclose(sh.gap_hours[0], -0.1)
    mk = lambda xs: pd.DataFrame({"fit_ok": [True] * len(xs), "offset": xs})
    assert verdict(mk([0.5, 0.4])) == "決めきれない"
