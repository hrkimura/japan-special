"""高齢化が成長に与える効果(stagnation_plan.md §15)。Maestas, Mullen & Powell の州の設計を国のパネルに移したもの。"""
import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS

from scripts.stagnation_convergence import levels_from_pwt
from scripts.stagnation_scm import OUT, ROOT

OECD38 = ["AUS", "AUT", "BEL", "CAN", "CHE", "CHL", "COL", "CRI", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA",
          "GBR", "GRC", "HUN", "IRL", "ISL", "ISR", "ITA", "JPN", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD", "NOR",
          "NZL", "POL", "PRT", "SVK", "SVN", "SWE", "TUR", "USA"]
GROUPS = ["0004", "0509", "1014", "1519", "2024", "2529", "3034", "3539", "4044", "4549", "5054", "5559", "6064",
          "6569", "7074", "7579", "80UP"]
START_YEARS = [1969, 1979, 1989, 1999, 2009]
OUTCOMES = ["Y/N20", "Y/E", "E/N20", "Y/EH", "H/E"]


def load_age_counts():
    """国×年×5歳階級の人数(WDI の男女別の割合 × 男女別の人口)。"""
    codes = {f"SP.POP.{g}.{s}.5Y": (g, s) for g in GROUPS for s in ("MA", "FE")}
    codes |= {"SP.POP.TOTL.MA.IN": ("TOT", "MA"), "SP.POP.TOTL.FE.IN": ("TOT", "FE")}
    wdi = pd.read_csv(ROOT / "data/wdi/WDICSV.csv",
                      usecols=lambda c: c in ("Country Code", "Indicator Code") or c.isdigit())
    wdi = wdi[wdi["Indicator Code"].isin(codes)]
    long = wdi.melt(id_vars=["Country Code", "Indicator Code"], var_name="year").dropna()
    long["group"] = long["Indicator Code"].map(lambda c: codes[c][0])
    long["sex"] = long["Indicator Code"].map(lambda c: codes[c][1])
    long = long.rename(columns={"Country Code": "country"}).astype({"year": int})
    return counts_from_shares(long)


def counts_from_shares(long):
    tot = long[long.group == "TOT"].set_index(["country", "year", "sex"])["value"]
    sh = long[long.group != "TOT"].set_index(["country", "year", "sex", "group"])["value"]
    n = (sh / 100 * tot.reindex(sh.index.droplevel("group")).to_numpy()).groupby(["country", "year", "group"]).sum()
    return n.unstack("group")[GROUPS]


def cohort_survival(N, countries, t):
    """サンプル全体の10年のコホート残存率。キーは t年の階級、70歳以上は '70UP'。"""
    a = N.xs(t, level="year").loc[countries].sum()
    b = N.xs(t + 10, level="year").loc[countries].sum()
    s = {}
    for i, g in enumerate(GROUPS[:-3]):
        s[g] = b[GROUPS[i + 2]] / a[g]
    s["70UP"] = b["80UP"] / (a["7074"] + a["7579"] + a["80UP"])
    return s


def aging(N, c, t):
    """ln(60歳以上 / 20歳以上)。"""
    row = N.loc[(c, t)]
    return np.log(row[GROUPS[12:]].sum() / row[GROUPS[4:]].sum())


def predicted_aging(N, c, t, s):
    """t年の年齢構成と残存率 s から予測した t+10年の ln(60歳以上 / 20歳以上)。"""
    row = N.loc[(c, t)]
    old70 = row["7074"] + row["7579"] + row["80UP"]
    n60 = sum(row[g] * s[g] for g in ("5054", "5559", "6064", "6569")) + old70 * s["70UP"]
    n20 = sum(row[g] * s[g] for g in GROUPS[2:14]) + old70 * s["70UP"]
    return np.log(n60 / n20)


def build_panel(N, lv, countries):
    """lv: 国×年の ln(Y)・ln(N20)・ln(E)・ln(H)・期首の水準を持つ表(index: country, year)。"""
    rows = []
    for t in START_YEARS:
        s = cohort_survival(N, countries, t)
        for c in countries:
            a0, a1 = aging(N, c, t), aging(N, c, t + 10)
            r = {"country": c, "start": t, "dA": a1 - a0, "Z": predicted_aging(N, c, t, s) - a0,
                 "level0": lv.loc[(c, t), "lnY_N20_ppp"]}
            d = lv.loc[(c, t + 10)] - lv.loc[(c, t)]
            r["Y/N20"] = d.lnY - d.lnN20
            r["Y/E"] = d.lnY - d.lnE
            r["E/N20"] = d.lnE - d.lnN20
            r["Y/EH"] = d.lnY - d.lnE - d.lnH
            r["H/E"] = d.lnH
            rows.append(r)
    return pd.DataFrame(rows).dropna()


def iv_fit(panel, outcome, country_fe=False):
    df = panel.copy()
    exog = pd.get_dummies(df["start"], prefix="p", drop_first=True, dtype=float)
    exog.insert(0, "const", 1.0)
    exog["level0"] = df["level0"]
    if country_fe:
        exog = exog.join(pd.get_dummies(df["country"], prefix="c", drop_first=True, dtype=float))
    m = IV2SLS(df[outcome], exog, df[["dA"]], df[["Z"]]).fit(cov_type="clustered", clusters=df["country"])
    return m


def load_levels_panel(countries):
    pwt = pd.read_stata(ROOT / "data/pwt/pwt.dta",
                        columns=["countrycode", "year", "rgdpna", "rgdpo", "pop", "emp", "avh"])
    pwt = pwt[pwt.countrycode.isin(countries)].assign(year=lambda d: d.year.astype(int), wa=np.nan)
    lvl = levels_from_pwt(pwt)
    return pwt, lvl


def main():
    N = load_age_counts()
    pwt, lvl = load_levels_panel(OECD38)
    n20 = N[GROUPS[4:]].sum(axis=1).rename("N20")
    d = pwt.set_index(["countrycode", "year"])
    d.index.names = ["country", "year"]
    lv = pd.DataFrame({"lnY": np.log(d.rgdpna), "lnE": np.log(d.emp), "lnH": np.log(d.avh)})
    lv = lv.join(np.log(n20).rename("lnN20"))
    ypc = lvl.set_index(["countrycode", "year"])["Y/N"] + np.log(pwt.set_index(["countrycode", "year"])["pop"] * 1e6)
    ypc.index.names = ["country", "year"]
    lv["lnY_N20_ppp"] = ypc - lv["lnN20"]
    countries = [c for c in OECD38 if all((c, y) in lv.index and lv.loc[(c, y)].notna().all() and (c, y) in N.index
                                          for y in range(1969, 2020, 10))]
    print(f"国の数 {len(countries)}: 除外 {sorted(set(OECD38) - set(countries))}")
    panel = build_panel(N, lv, countries)
    panel.to_csv(OUT / "aging_panel.csv", index=False)
    res = []
    for fe in (False, True):
        for outcome in OUTCOMES:
            m = iv_fit(panel, outcome, country_fe=fe)
            fs = m.first_stage.diagnostics.loc["dA"]
            ci = m.conf_int().loc["dA"]
            res.append({"outcome": outcome, "country_fe": fe, "beta": m.params["dA"], "se": m.std_errors["dA"],
                        "ci_lo": ci["lower"], "ci_hi": ci["upper"], "first_stage_F": fs["f.stat"], "n": m.nobs})
            print(f"FE={fe!s:5s} {outcome:6s} β={m.params['dA']:+.3f} (SE {m.std_errors['dA']:.3f}) "
                  f"95%CI [{ci['lower']:+.3f}, {ci['upper']:+.3f}]  第1段階F={fs['f.stat']:.1f}  n={m.nobs}")
    pd.DataFrame(res).to_csv(OUT / "aging_iv.csv", index=False)
    jp = panel[(panel.country == "JPN") & (panel.start >= 1989)]
    print("日本 1989→2019 の ΔlnA 合計:", round(jp.dA.sum(), 3), " 予測(操作変数):", round(jp.Z.sum(), 3))


if __name__ == "__main__":
    main()
