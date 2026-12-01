import sys
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import count_extremes, is_scale_free, two_sided_rank_p

d = sys.argv[1]
countries = pd.read_csv(f"{d}/WDICountry.csv")
countries = countries[countries["Region"].notna()]
codes = set(countries["Country Code"])

df = pd.read_csv(f"{d}/WDICSV.csv")
df = df[df["Country Code"].isin(codes)]
years = [str(y) for y in range(2015, 2025)]
latest = df[years].ffill(axis=1).iloc[:, -1]
df = df.assign(v=latest)[["Country Code", "Indicator Code", "Indicator Name", "v"]].dropna()
wide = df.pivot(index="Indicator Code", columns="Country Code", values="v")
names = df.drop_duplicates("Indicator Code").set_index("Indicator Code")["Indicator Name"]

pop = wide.loc["SP.POP.TOTL"]

free = [i for i in wide.index if is_scale_free(names[i])]


def analyze(w, label):
    w = w[w["JPN"].notna() & (w.notna().sum(axis=1) >= 100)]
    avail = w.notna().sum(axis=0)
    rec, tail = count_extremes(w, 0.025)
    rows = []
    for ind, s in w.iterrows():
        s = s.dropna()
        rh = int(s.rank(ascending=False, method="max")["JPN"])
        rl = int(s.rank(method="max")["JPN"])
        rows.append((ind, names[ind], len(s), rh, rl, s["JPN"], two_sided_rank_p(s, "JPN")))
    keep = avail >= 0.5 * len(w)
    out = {}
    for nm, cnt in [("record", rec), ("tail2.5", tail)]:
        frac = cnt[keep].sort_values(ascending=False)
        pj = (frac >= frac["JPN"]).sum() / len(frac)
        out[nm] = (frac, pj)
        print(f"[{label}] {nm}: 指標数={len(w)}, 国数={len(frac)}, 日本の割合={frac['JPN']:.4f}, "
              f"日本の順位={int((frac > frac['JPN']).sum()) + 1}, p={pj:.3f}")
        print("  上位10:", ", ".join(f"{c}:{v:.3f}" for c, v in frac.head(10).items()))
    t = pd.DataFrame(rows, columns=["code", "name", "N", "rank_from_top", "rank_from_bottom", "JPN", "p"])
    t["q_BY"] = multipletests(t["p"], method="fdr_by")[1]
    t["q_BH"] = multipletests(t["p"], method="fdr_bh")[1]
    return t.sort_values("p"), out


big = pop.index[pop >= 1e6]
t_big, o_big = analyze(wide.loc[free, big], "スケール除外・人口100万以上")
from analysis_utils import save_unit_scores
save_unit_scores("WDI", "1位・最下位の割合", o_big["record"][0])
save_unit_scores("WDI", "上下の数%に入る割合", o_big["tail2.5"][0])
t_all, _ = analyze(wide.loc[free], "スケール除外・全国・地域")
t_big.to_csv("results/wdi_japan_indicators_pop1M_scalefree.csv", index=False)
print("BYでq<0.05:", (t_big.q_BY < 0.05).sum(), " BHでq<0.05:", (t_big.q_BH < 0.05).sum(),
      " 最小p:", t_big.p.min())
