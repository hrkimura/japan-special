import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import two_sided_rank_p

d = pd.read_stata("data/gps/country.dta").set_index("isocode")
V = ["patience", "risktaking", "posrecip", "negrecip", "altruism", "trust"]
X = d[V].dropna()
Z = (X - X.mean()) / X.std()

dist = {}
for c in Z.index:
    o = Z.drop(c)
    dlt = (Z.loc[c] - o.mean()).values
    dist[c] = float(np.sqrt(dlt @ np.linalg.inv(np.cov(o.values.T)) @ dlt))
dist = pd.Series(dist)
rms = np.sqrt((Z ** 2).mean(axis=1))
for nm, s in [("J1 マハラノビス距離(1国除外)", dist), ("比較: 二乗平均の平方根", rms)]:
    k = int((s >= s["JPN"]).sum())
    print(f"{nm}: 国数={len(s)}, 日本の順位={k}, p={k / len(s):.3f}, 上位5: {', '.join(d.country[s.sort_values(ascending=False).index[:5]])}")

rows = []
for v in V:
    s = X[v]
    rows.append(dict(dataset="GPS", indicator=v, N=len(s), JPN=s["JPN"], median=s.median(),
                     rank_top=int(s.rank(ascending=False, method="max")["JPN"]),
                     rank_bottom=int(s.rank(method="max")["JPN"]),
                     top=d.country[s.idxmax()], bottom=d.country[s.idxmin()], p=two_sided_rank_p(s, "JPN")))
t = pd.DataFrame(rows)
t["q_BY6"] = multipletests(t.p, method="fdr_by")[1]
old = pd.read_csv("results/small_datasets_japan.csv")
allp = pd.concat([old.p, t.p], ignore_index=True)
t["q_BY49"] = multipletests(allp, method="fdr_by")[1][-len(t):]
print("日本のz値:", Z.loc["JPN"].round(2).to_dict())
print(t.round(3).to_string(index=False))
t.to_csv("results/gps_japan.csv", index=False)
