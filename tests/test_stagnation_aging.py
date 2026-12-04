import numpy as np
import pandas as pd

from scripts.stagnation_aging import (GROUPS, START_YEARS, aging, build_panel, cohort_survival, counts_from_shares,
                                      iv_fit, predicted_aging)


def test_counts_from_shares():
    rows = [{"country": "A", "year": 2000, "group": "TOT", "sex": "MA", "value": 1000.0},
            {"country": "A", "year": 2000, "group": "TOT", "sex": "FE", "value": 2000.0}]
    for g in GROUPS:
        rows.append({"country": "A", "year": 2000, "group": g, "sex": "MA", "value": 100 / len(GROUPS)})
        rows.append({"country": "A", "year": 2000, "group": g, "sex": "FE", "value": 0.0 if g != "0004" else 100.0})
    n = counts_from_shares(pd.DataFrame(rows))
    assert list(n.columns) == GROUPS
    assert np.isclose(n.loc[("A", 2000), "0004"], 1000 / len(GROUPS) + 2000)
    assert np.isclose(n.loc[("A", 2000)].sum(), 3000)


def _closed_population(countries, seed=0, surv=None):
    """10年ごとに2階級ずつ進み、階級ごとに決まった残存率で減る閉じた人口。70歳以上はまとめて扱う。"""
    rng = np.random.default_rng(seed)
    surv = surv or {g: 0.99 - 0.05 * i * (i > 8) for i, g in enumerate(GROUPS)}
    rows = {}
    for c in countries:
        cur = rng.uniform(1, 10, len(GROUPS))
        for y in range(1969, 2030, 10):
            rows[(c, y)] = cur.copy()
            nxt = np.zeros(len(GROUPS))
            nxt[:2] = rng.uniform(1, 10, 2)
            for i in range(len(GROUPS) - 3):
                nxt[i + 2] = cur[i] * surv[GROUPS[i]]
            nxt[-1] = (cur[-3] + cur[-2] + cur[-1]) * 0.5
            cur = nxt
    N = pd.DataFrame.from_dict(rows, orient="index", columns=GROUPS)
    N.index = pd.MultiIndex.from_tuples(N.index, names=["country", "year"])
    return N, surv


def test_cohort_survival_recovers_true_rates():
    N, surv = _closed_population(["A", "B", "C"])
    s = cohort_survival(N, ["A", "B", "C"], 1979)
    for g in GROUPS[:-3]:
        assert np.isclose(s[g], surv[g])
    assert np.isclose(s["70UP"], 0.5)


def test_predicted_aging_equals_actual_in_closed_population():
    N, _ = _closed_population(["A", "B"])
    s = cohort_survival(N, ["A", "B"], 1989)
    for c in ("A", "B"):
        assert np.isclose(predicted_aging(N, c, 1989, s), aging(N, c, 1999))
    row = N.loc[("A", 1989)]
    assert np.isclose(aging(N, "A", 1989), np.log(row[GROUPS[12:]].sum() / row[GROUPS[4:]].sum()))


def test_build_panel_differences():
    N, _ = _closed_population(["A", "B"])
    idx = pd.MultiIndex.from_product([["A", "B"], range(1969, 2030, 10)], names=["country", "year"])
    rng = np.random.default_rng(1)
    lv = pd.DataFrame(rng.normal(size=(len(idx), 5)), index=idx, columns=["lnY", "lnE", "lnH", "lnN20", "lnY_N20_ppp"])
    p = build_panel(N, lv, ["A", "B"]).set_index(["country", "start"])
    d = lv.loc[("B", 1999)] - lv.loc[("B", 1989)]
    r = p.loc[("B", 1989)]
    assert np.isclose(r["Y/N20"], d.lnY - d.lnN20) and np.isclose(r["Y/E"], d.lnY - d.lnE)
    assert np.isclose(r["E/N20"], d.lnE - d.lnN20) and np.isclose(r["Y/EH"], d.lnY - d.lnE - d.lnH)
    assert np.isclose(r["H/E"], d.lnH) and np.isclose(r["level0"], lv.loc[("B", 1989), "lnY_N20_ppp"])
    assert np.isclose(r["dA"], aging(N, "B", 1999) - aging(N, "B", 1989))
    assert np.isclose(r["Z"], r["dA"])
    assert len(p) == 2 * len(START_YEARS)


def test_iv_fit_recovers_beta_where_ols_is_biased():
    rng = np.random.default_rng(2)
    rows = []
    for c in range(40):
        for t in START_YEARS:
            z = rng.normal()
            u = rng.normal()
            dA = 0.8 * z + 0.5 * u + rng.normal(scale=0.2)
            rows.append({"country": f"C{c}", "start": t, "Z": z, "dA": dA, "level0": rng.normal(),
                         "y": -0.5 * dA + 0.05 * (t - 1969) / 10 + u})
    p = pd.DataFrame(rows)
    m = iv_fit(p, "y")
    assert abs(m.params["dA"] - (-0.5)) < 0.1
    ols = np.polyfit(p.dA, p.y, 1)[0]
    assert ols > -0.2
    assert m.first_stage.diagnostics.loc["dA", "f.stat"] > 100
    m2 = iv_fit(p, "y", country_fe=True)
    assert abs(m2.params["dA"] - (-0.5)) < 0.15 and "c_C1" in m2.params.index


def test_iv_fit_clusters_by_country():
    from linearmodels.iv import IV2SLS
    rng = np.random.default_rng(3)
    rows = []
    for c in range(30):
        cz, cu = rng.normal(), rng.normal()
        for t in START_YEARS:
            z = cz + 0.3 * rng.normal()
            dA = z + rng.normal(scale=0.3)
            rows.append({"country": f"C{c}", "start": t, "Z": z, "dA": dA, "level0": rng.normal(),
                         "y": -0.5 * dA + cu + 0.1 * rng.normal()})
    p = pd.DataFrame(rows)
    m = iv_fit(p, "y")
    exog = m.model.exog.pandas
    robust = IV2SLS(p["y"], exog, p[["dA"]], p[["Z"]]).fit(cov_type="robust")
    assert m.std_errors["dA"] > 1.5 * robust.std_errors["dA"]
    clustered = IV2SLS(p["y"], exog, p[["dA"]], p[["Z"]]).fit(cov_type="clustered", clusters=p["country"])
    assert np.isclose(m.std_errors["dA"], clustered.std_errors["dA"])
