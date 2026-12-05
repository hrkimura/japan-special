"""日本の停滞の合成コントロール分析(計画: stagnation_plan.md)。

python -m scripts.stagnation_scm で results/stagnation/ に書き出す。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.scm import ascm_cv_lambda, ascm_weights, rmspe, scm, sdid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stagnation"

DONORS_MAIN = ["AUS", "AUT", "BEL", "CAN", "CHE", "DNK", "ESP", "FIN", "FRA", "GBR", "GRC", "IRL", "ITA", "NLD",
               "NOR", "NZL", "PRT", "SWE", "USA"]
DONOR_SETS = {
    "main": DONORS_MAIN,
    "no_nordic": [c for c in DONORS_MAIN if c not in ("FIN", "NOR", "SWE")],
    "plus_kor": DONORS_MAIN + ["KOR"],
    # ADH (2015) の16か国から日本を除いたもの(1990年代に構造的ショックを受けた CAN FIN SWE IRL を除く)
    "adh": ["AUS", "AUT", "BEL", "DNK", "ESP", "FRA", "GBR", "GRC", "ITA", "NLD", "NOR", "NZL", "PRT", "CHE", "USA"],
}
OUTCOMES = ["Y/N", "Y/WA", "Y/H"]
METHODS = ["SCM", "dSCM", "ASCM", "SDID"]
FIRST_YEAR, LAST_YEAR = 1970, 2019


def load_panel():
    pwt = pd.read_stata(ROOT / "data/pwt/pwt.dta", columns=["countrycode", "year", "rgdpna", "pop", "emp", "avh"])
    wdi = pd.read_csv(ROOT / "data/wdi/WDICSV.csv",
                      usecols=lambda c: c in ("Country Code", "Indicator Code") or c.isdigit())
    wa = wdi[wdi["Indicator Code"] == "SP.POP.1564.TO"].drop(columns="Indicator Code")
    wa = wa.melt(id_vars="Country Code", var_name="year", value_name="wa").dropna()
    wa = wa.rename(columns={"Country Code": "countrycode"}).astype({"year": int})
    d = pwt.merge(wa, on=["countrycode", "year"], how="left")
    return outcomes_from_levels(d)


def outcomes_from_levels(d):
    """PWT の pop・emp は百万人単位、WDI の人口は人単位。対数の水準は後で国ごとに引くので単位は結果に効かない。"""
    o = pd.DataFrame({"countrycode": d["countrycode"], "year": d["year"].astype(int)})
    o["Y/N"] = np.log(d["rgdpna"] / d["pop"])
    o["Y/WA"] = np.log(d["rgdpna"] / d["wa"])
    o["Y/H"] = np.log(d["rgdpna"] / (d["emp"] * d["avh"]))
    o["H/E"] = np.log(d["avh"])
    o["Y/E"] = np.log(d["rgdpna"] / d["emp"])
    return o


def outcome_matrix(o, outcome, units, base_year):
    """行=年、列=国。各国の値から base_year(処置前の最終年)の値を引く。"""
    w = o.pivot(index="year", columns="countrycode", values=outcome).loc[FIRST_YEAR:LAST_YEAR, units]
    if w.isna().any().any():
        bad = w.columns[w.isna().any()].tolist()
        raise ValueError(f"{outcome}: 欠損のある国 {bad}")
    return w - w.loc[base_year]


def estimate(method, y1, Y0, T0):
    """全期間の差(実際 − 反事実)と処置前RMSPEを返す。y1: (T,), Y0: (T, J)。"""
    y1pre, Y0pre = y1[:T0], Y0[:T0]
    if method in ("SCM", "dSCM"):
        w, c = scm(y1pre, Y0pre, demean=(method == "dSCM"))
        gap = y1 - (c + Y0 @ w)
    elif method == "ASCM":
        g = ascm_weights(y1pre, Y0pre, ascm_cv_lambda(y1pre, Y0pre))
        gap = y1 - Y0 @ g
    elif method == "SDID":
        tau, omega, lam = sdid(y1pre, Y0pre, y1[T0:], Y0[T0:])
        pre = y1pre - Y0pre @ omega
        gap = np.concatenate([pre - lam @ pre, tau])
    else:
        raise ValueError(method)
    return gap, rmspe(gap[:T0])


def placebo_rank(ratios, treated):
    """処置後/処置前 RMSPE の比が treated より大きい単位の数 + 1(大きいほど異常)。同点は不利な側に数える。"""
    r = ratios[treated]
    return int(sum(v >= r for k, v in ratios.items() if k != treated)) + 1


def run_one(o, outcome, method, donors, treat_year, treated="JPN"):
    base = treat_year - 1
    units = [treated] + donors
    M = outcome_matrix(o, outcome, units, base)
    years = M.index.to_numpy()
    T0 = int((years < treat_year).sum())
    rows, ratios, fits = [], {}, {}
    for u in units:
        others = [c for c in units if c != u and c != treated] if u != treated else donors
        gap, pre = estimate(method, M[u].to_numpy(), M[others].to_numpy(), T0)
        ratios[u] = rmspe(gap[T0:]) / pre if pre > 0 else np.inf
        fits[u] = pre
        rows.append(pd.DataFrame({"unit": u, "year": years, "gap": gap}))
    gaps = pd.concat(rows)
    jp = gaps[gaps.unit == treated].set_index("year").gap
    summary = {"outcome": outcome, "method": method, "treat_year": treat_year, "n_donors": len(donors),
               "pre_rmspe": fits[treated], "gap_last": jp.loc[LAST_YEAR],
               "gap_mean_post": jp.loc[treat_year:].mean(),
               "rank": placebo_rank(ratios, treated), "n_units": len(units)}
    summary["p"] = summary["rank"] / summary["n_units"]
    return summary, gaps


def main(donor_sets=None, tag=""):
    OUT.mkdir(parents=True, exist_ok=True)
    o = load_panel()
    sets = DONOR_SETS if donor_sets is None else {k: DONOR_SETS[k] for k in donor_sets}
    summaries, all_gaps = [], []
    for treat_year in (1991, 1986):
        for set_name, donors in sets.items():
            for outcome in OUTCOMES:
                for method in METHODS:
                    s, g = run_one(o, outcome, method, donors, treat_year)
                    s["donor_set"] = set_name
                    summaries.append(s)
                    g = g.assign(outcome=outcome, method=method, treat_year=treat_year, donor_set=set_name)
                    all_gaps.append(g)
                    print(f"{treat_year} {set_name:9s} {outcome:4s} {method:4s} pre={s['pre_rmspe']:.4f} "
                          f"gap{LAST_YEAR}={s['gap_last']:+.3f} rank={s['rank']}/{s['n_units']}", flush=True)
    pd.DataFrame(summaries).to_csv(OUT / f"scm_summary{tag}.csv", index=False)
    pd.concat(all_gaps).to_csv(OUT / f"scm_gaps{tag}.csv", index=False)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main(sys.argv[1].split(","), "_" + sys.argv[1].replace(",", "_"))
    else:
        main()
