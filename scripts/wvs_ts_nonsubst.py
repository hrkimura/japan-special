import re, sys
import pandas as pd
f = sys.argv[1]
cols = pd.read_csv(f, nrows=0).columns
items = [c for c in cols if re.match(r"^[A-I]\d", c)]
parts = []
for ch in pd.read_csv(f, usecols=["S002VS", "COUNTRY_ALPHA"] + items, chunksize=40000, low_memory=False):
    ch = ch[ch.S002VS.isin([5, 6, 7])]
    ch[items] = ch[items].apply(pd.to_numeric, errors="coerce").astype("float32")
    parts.append(ch)
df = pd.concat(parts, ignore_index=True)
for w in [5, 6, 7]:
    d = df[df.S002VS == w]; X = d[items]
    asked = X.notna() & ~X.isin([-3, -4, -5])
    ok = asked.groupby(d.COUNTRY_ALPHA).mean() > 0.5
    r = X.isin([-1, -2]).where(asked).groupby(d.COUNTRY_ALPHA).mean().where(ok)
    r = r[r.columns[r.notna().sum() >= 30]].mean(axis=1).dropna().sort_values(ascending=False)
    k = (r >= r["JPN"]).sum()
    print(f"第{w}波: 「分からない」+「無回答」率 日本 {r['JPN']:.3f}、{k}/{len(r)} (p={k/len(r):.3f}) 上位:",
          ", ".join(f"{c}:{v:.3f}" for c, v in r.head(4).items()))
