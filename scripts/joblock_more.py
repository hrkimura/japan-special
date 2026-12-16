"""手元の別のデータでの確認(joblock_plan.md §18 の G2・G3)。"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
OUT = ROOT / "results/joblock"

ISO2_3 = {"AT": "AUT", "AU": "AUS", "BE": "BEL", "CH": "CHE", "CL": "CHL", "CN": "CHN", "CZ": "CZE", "DE": "DEU",
          "DK": "DNK", "EE": "EST", "ES": "ESP", "FI": "FIN", "FR": "FRA", "GB": "GBR", "GE": "GEO", "HR": "HRV",
          "HU": "HUN", "IL": "ISR", "IN": "IND", "IS": "ISL", "JP": "JPN", "LT": "LTU", "LV": "LVA", "MX": "MEX",
          "NO": "NOR", "NZ": "NZL", "PH": "PHL", "PL": "POL", "RU": "RUS", "SE": "SWE", "SI": "SVN", "SK": "SVK",
          "SR": "SUR", "TW": "TWN", "US": "USA", "VE": "VEN", "ZA": "ZAF"}
# Hofstede のデータは独自の国コードを使う(ISO と同じものは載せない)
HOF = {"AUS": "AUL", "CHE": "SWI", "CHN": "CHI", "DEU": "GER", "DNK": "DEN", "ESP": "SPA", "HRV": "CRO",
       "ISL": "ICE", "LTU": "LIT", "LVA": "LAT", "PHL": "PHI", "SVN": "SLV", "SVK": "SLK", "TWN": "TAI",
       "ZAF": "SAF", "IRL": "IRE", "PRT": "POR", "SGP": "SIN", "NLD": "NET"}
# 1990年時点のOECD加盟国
OECD_1990 = {"AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU", "GRC", "ISL", "IRL", "ITA", "JPN", "LUX", "NLD",
             "NZL", "NOR", "PRT", "ESP", "SWE", "CHE", "TUR", "GBR", "USA"}


def wvs_1990(w):
    """WVS 第2波の被雇用者(常勤・パート)の仕事の満足度と決める自由。国ごとの重み付き平均。"""
    s = w[(w.S002VS == 2) & w.X028.isin([1, 2]) & w.C033.between(1, 10)].copy()
    s["low"] = (s.C033 <= 4).astype(float)
    s["free"] = s.C034.where(s.C034.between(1, 10))

    def agg(g):
        wt = g.S017
        f = g.free.notna()
        return pd.Series({"jobsat": np.average(g.C033, weights=wt), "low": np.average(g.low, weights=wt),
                          "free": np.average(g.free[f], weights=wt[f]) if f.any() else np.nan, "n": len(g)})
    return s.groupby("COUNTRY_ALPHA").apply(agg)


def rank_low(s, target):
    """値の低い方からの順位(同点は小さい方)。"""
    return int(s.rank(method="min")[target])


def growth(pwt, start, end):
    """1人当たり実質GDP(rgdpna/pop)の年平均成長率(%)。"""
    p = pwt[pwt.year.isin([start, end])].pivot(index="countrycode", columns="year", values="pc")
    return (np.power(p[end] / p[start], 1 / (end - start)) - 1) * 100


def explain_japan(y, x, jp="JPN"):
    """日本を除いた国での順位相関と直線の当てはめ。日本の超過のうち、予測で説明できる割合。"""
    k = y.index.intersection(x.dropna().index)
    y, x = y[k], x[k]
    o = [c for c in k if c != jp]
    rho = y[o].rank().corr(x[o].rank())
    b, a = np.polyfit(x[o], y[o], 1)
    excess = y[jp] - y[o].mean()
    pred = a + b * x[jp] - y[o].mean()
    pct = (x[o] < x[jp]).mean()
    return {"n": len(k), "rho": rho, "jp_pct": pct, "explained": pred / excess}


def country_features(year_from, year_to, hours_year):
    h = pd.read_csv(D / "hofstede/6d.csv", sep=";", na_values="#NULL!").set_index("ctr")
    inv = {v: k for k, v in HOF.items()}
    h.index = [inv.get(c, c) for c in h.index]
    g = pd.read_stata(D / "gps/country.dta").set_index("isocode")
    pwt = pd.read_stata(D / "pwt/pwt.dta")
    pwt["pc"] = pwt.rgdpna / pwt["pop"]
    f = pd.concat([h[["pdi", "idv", "mas", "uai", "ltowvs", "ivr"]].astype(float),
                   g[["patience", "risktaking", "posrecip", "negrecip", "altruism", "trust"]]], axis=1)
    f["growth"] = growth(pwt, year_from, year_to)
    f["hours"] = pwt[pwt.year == hours_year].set_index("countrycode").avh
    return f


def main():
    lines = ["# 手元の別のデータでの確認(§18)", "", "## G2 WVS 第2波(1990年前後)"]
    w = pd.read_csv(D / "wvs_ts/wvs_job_extract.csv")
    t = wvs_1990(w)
    t.to_csv(OUT / "wvs1990_jobsat.csv")
    oe = t[t.index.isin(OECD_1990)]
    lines += [t.sort_values("jobsat").round(3).to_string(), "",
              f"日本の仕事の満足度: 低い方から {rank_low(t.jobsat, 'JPN')}/{len(t)}位、"
              f"当時のOECD加盟国では {rank_low(oe.jobsat, 'JPN')}/{len(oe)}位",
              f"日本の決める自由: 低い方から {rank_low(t.free.dropna(), 'JPN')}/{t.free.notna().sum()}位、"
              f"OECD加盟国では {rank_low(oe.free.dropna(), 'JPN')}/{oe.free.notna().sum()}位"]
    issp = pd.read_csv(OUT / "country_table.csv", index_col=0).dissat
    issp.index = [ISO2_3[c] for c in issp.index]
    piaac = pd.read_csv(OUT / "piaac_country_table.csv", index_col=0).dissat
    rows = []
    for name, y, f in [("ISSP", issp, country_features(1995, 2015, 2015)),
                       ("PIAAC", piaac, country_features(1999, 2019, 2019))]:
        for c in f.columns:
            r = explain_japan(y, f[c])
            rows.append({"survey": name, "feature": c, **r})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "country_features.csv", index=False)
    wide = r.pivot(index="feature", columns="survey", values=["n", "rho", "jp_pct", "explained"])
    lines += ["", "## G3 国の特徴と不満の割合(日本を除いた順位相関、日本の位置、日本の超過のうち説明できる割合)",
              wide.round(3).to_string()]
    (OUT / "more.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
