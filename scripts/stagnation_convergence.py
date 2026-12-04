"""収束の分析(stagnation_plan.md §13b): 1990年の米国比の水準から予測した伸びと、日本の実際の伸びを比べる。"""
import numpy as np
import pandas as pd

from scripts.stagnation_scm import DONOR_SETS, OUT, ROOT

LEVEL_YEAR = 2017


def load_levels():
    pwt = pd.read_stata(ROOT / "data/pwt/pwt.dta",
                        columns=["countrycode", "year", "rgdpna", "rgdpo", "pop", "emp", "avh"])
    wdi = pd.read_csv(ROOT / "data/wdi/WDICSV.csv",
                      usecols=lambda c: c in ("Country Code", "Indicator Code") or c.isdigit())
    wa = wdi[wdi["Indicator Code"] == "SP.POP.1564.TO"].drop(columns="Indicator Code")
    wa = wa.melt(id_vars="Country Code", var_name="year", value_name="wa").dropna()
    wa = wa.rename(columns={"Country Code": "countrycode"}).astype({"year": int})
    d = pwt.assign(year=pwt.year.astype(int)).merge(wa, on=["countrycode", "year"], how="left")
    return levels_from_pwt(d)


def levels_from_pwt(d):
    """rgdpna(各国の不変価格、伸びに使う)を LEVEL_YEAR の rgdpo(購買力平価、水準に使う)に合わせた実質GDP。

    PWT の rgdpo は百万ドル、pop・emp は百万人、WDI の wa は人なので、wa だけ百万人に直す。
    """
    d = d.copy()
    anchor = d[d.year == LEVEL_YEAR].set_index("countrycode")
    scale = (anchor["rgdpo"] / anchor["rgdpna"]).rename("scale")
    d = d.merge(scale, left_on="countrycode", right_index=True)
    y = d["rgdpna"] * d["scale"]
    return pd.DataFrame({"countrycode": d["countrycode"], "year": d["year"],
                         "Y/N": np.log(y / d["pop"]), "Y/WA": np.log(y / (d["wa"] / 1e6)),
                         "Y/H": np.log(y / (d["emp"] * d["avh"]))})


def convergence(lv, outcome, units, y0, y1, treated="JPN", ref="USA"):
    """伸び g = ln(x_y1) - ln(x_y0) を、y0 年の米国比 r = ln(x/x_USA) に回帰する(処置国は除く)。

    返り値: 各国の (r, g, 予測, 残差)。ドナーの残差は一つ抜き、処置国の残差は全ドナーで当てた回帰による。
    """
    w = lv.pivot(index="year", columns="countrycode", values=outcome)
    r = w.loc[y0, units] - w.loc[y0, ref]
    g = w.loc[y1, units] - w.loc[y0, units]
    donors = [u for u in units if u != treated]
    rows = []
    for u in units:
        fit_on = [c for c in donors if c != u]
        b, a = np.polyfit(r[fit_on], g[fit_on], 1)
        pred = a + b * r[u]
        rows.append({"unit": u, "rel_us": r[u], "growth": g[u], "pred": pred, "resid": g[u] - pred, "slope": b})
    out = pd.DataFrame(rows).set_index("unit")
    out["rank_low"] = out["resid"].rank(method="max").astype(int)
    return out


def main():
    lv = load_levels()
    res = []
    for set_name in ("main", "adh"):
        units = ["JPN"] + DONOR_SETS[set_name]
        if "USA" not in units:
            raise ValueError("米国を基準にするので米国が必要")
        for outcome in ("Y/N", "Y/WA", "Y/H"):
            c = convergence(lv, outcome, units, 1990, 2019)
            j = c.loc["JPN"]
            print(f"{set_name:4s} {outcome:4s} 1990年の米国比 {np.exp(j.rel_us):.2f}  伸び {j.growth:.3f}  "
                  f"予測 {j.pred:.3f}  残差 {j.resid:+.3f}  低い方から {j.rank_low}/{len(c)}  傾き {j.slope:.2f}")
            res.append(c.assign(outcome=outcome, donor_set=set_name).reset_index())
    rel = lv.pivot_table(index="year", columns="countrycode", values=["Y/N", "Y/WA", "Y/H"])
    us = {k: rel[k]["USA"] for k in ("Y/N", "Y/WA", "Y/H")}
    jp = pd.DataFrame({k: np.exp(rel[k]["JPN"] - us[k]) for k in us}).loc[1970:2019]
    print("日本の米国比:\n", jp.loc[[1970, 1980, 1990, 1991, 2000, 2010, 2019]].round(3).to_string())
    pd.concat(res).to_csv(OUT / "convergence.csv", index=False)
    jp.to_csv(OUT / "japan_relative_to_us.csv")


if __name__ == "__main__":
    main()
