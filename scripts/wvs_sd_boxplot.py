import re, sys
import numpy as np, pandas as pd
f = sys.argv[1]
items = [c for c in pd.read_csv(f, nrows=0).columns if re.fullmatch(r"Q\d+", c) and int(c[1:]) <= 259]
df = pd.read_csv(f, usecols=["B_COUNTRY_ALPHA", "W_WEIGHT"] + items, low_memory=False)
X = df[items].apply(pd.to_numeric, errors="coerce").where(lambda x: x >= 0)
ten = [q for q in items if X[q].max() == 10 and X[q].nunique() >= 6]
low = high = n = 0
ranks = []
for q in ten:
    d = pd.DataFrame({"c": df.B_COUNTRY_ALPHA, "w": df.W_WEIGHT, "x": X[q]}).dropna()
    g = d.groupby("c")
    mu = g.apply(lambda s: np.average(s.x, weights=s.w))
    sd = g.apply(lambda s: np.sqrt(np.average((s.x - mu[s.name]) ** 2, weights=s.w)))
    if "JPN" not in sd or len(sd) < 40: continue
    q1, q3 = sd.quantile([.25, .75]); iqr = q3 - q1
    n += 1; low += sd["JPN"] < q1 - 1.5 * iqr; high += sd["JPN"] > q3 + 1.5 * iqr
    ranks.append(sd.rank(pct=True)["JPN"])
print(f"10段階尺度 {n}問: 日本が下側の外れ値 {low}問、上側の外れ値 {high}問、"
      f"日本のSDの順位の中央値 {np.median(ranks):.2f}、下位25%に入る質問 {np.mean(np.array(ranks) <= .25):.0%}")
