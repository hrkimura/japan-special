import json
import re

import pandas as pd

for f, lab in [("ZA8000_v2-0-0", "ISSP 2021 健康と医療"), ("ZA10000_v2-0-0", "ISSP 2022 家族と性役割")]:
    d = pd.read_stata(f"data/issp/{f}.dta", convert_categoricals=False)
    w = d.WEIGHT_COM.fillna(1.0)
    items = [c for c in d.columns if re.fullmatch(r"v\d+[a-z]?", c) and (d[c] == -8).any()]
    rates = []
    for q in items:
        x = pd.to_numeric(d[q], errors="coerce")
        asked = (x >= 0) | (x == -8)
        rates.append(((x == -8) * w)[asked].groupby(d.c_alphan[asked]).sum() / w[asked].groupby(d.c_alphan[asked]).sum())
    s = pd.concat(rates, axis=1).mean(axis=1).sort_values(ascending=False) * 100
    k = int((s >= s["JP"]).sum())
    print(f"{lab}: 「選べない」のある質問 {len(items)}、日本 {s['JP']:.1f}% {k}/{len(s)}位、中央値 {s.median():.1f}%、上位: "
          + ", ".join(f"{c} {v:.1f}" for c, v in s.head(5).items()))

cb = json.load(open("results/wvs_codebook.json"))
items = [c for c in pd.read_csv("data/wvs/WVS_Cross-National_Wave_7_csv_v6_0.csv", nrows=0).columns
         if re.fullmatch(r"Q\d+", c) and int(c[1:]) <= 259]
df = pd.read_csv("data/wvs/WVS_Cross-National_Wave_7_csv_v6_0.csv", usecols=["B_COUNTRY_ALPHA"] + items, low_memory=False)
X = df[items].apply(pd.to_numeric, errors="coerce")
asked = X.notna() & ~X.isin([-3, -4, -5])
dk = (X == -1).where(asked).groupby(df.B_COUNTRY_ALPHA).mean()
gap = (dk.loc["JPN"] - dk.drop("JPN").median()).sort_values(ascending=False)
rank1 = (dk.rank(ascending=False, method="min").loc["JPN"] == 1).sum()
print(f"WVS7: 日本の「分からない」が66か国中で最も高い質問 {rank1}/{dk.shape[1]}")
print("日本の「分からない」が他国の中央値より最も高い質問:")
for q in gap.index[:12]:
    lab = cb.get(q, {}).get("label", "") if isinstance(cb.get(q), dict) else ""
    print(f"  {q} {lab[:55]}: 日本 {dk.loc['JPN', q]*100:.0f}%、他国の中央値 {dk.drop('JPN')[q].median()*100:.0f}%")
