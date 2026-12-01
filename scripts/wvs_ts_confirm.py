import re, sys
import numpy as np, pandas as pd

from core import one_sided_rank_p
f = sys.argv[1]
cols = pd.read_csv(f, nrows=0).columns
items = [c for c in cols if re.match(r"^[A-I]\d", c)]
use = ["S002VS", "COUNTRY_ALPHA", "S017"] + items
parts = []
for ch in pd.read_csv(f, usecols=use, chunksize=40000, low_memory=False):
    ch = ch[ch.S002VS.isin([5, 6, 7])]
    ch[items] = ch[items].apply(pd.to_numeric, errors="coerce").astype("float32")
    parts.append(ch)
df = pd.concat(parts, ignore_index=True)
del parts
print("回答者", len(df), "項目", len(items))


def share(d, var, code):
    x = d[[var, "S017", "COUNTRY_ALPHA"]]
    x = x[x[var] >= 0]
    return (x.S017 * (x[var] == code)).groupby(x.COUNTRY_ALPHA).sum() / x.S017.groupby(x.COUNTRY_ALPHA).sum()


j7 = df[(df.S002VS == 7) & (df.COUNTRY_ALPHA == "JPN")]
for var, code, ref in [("E018", 1, "Q45=1 0.019"), ("E012", 1, "Q151=1 0.213"), ("E069_01", 4, "Q64=4 0.450")]:
    print(f"照合 第7波 日本 {var}={code}: {share(j7, var, code).get('JPN', np.nan):.3f}  (第7波単独ファイル {ref})")


res = {}
for w in [5, 6]:
    d = df[df.S002VS == w]
    if "JPN" not in set(d.COUNTRY_ALPHA):
        print("日本なし", w); continue
    X = d[items]
    asked = X.notna() & ~X.isin([-3, -4, -5])
    ok = asked.groupby(d.COUNTRY_ALPHA).mean() > 0.5
    dk_item = (X == -1).where(asked).groupby(d.COUNTRY_ALPHA).mean().where(ok)
    keep = dk_item.columns[dk_item.notna().sum() >= 30]
    dk = dk_item[keep].mean(axis=1)
    out = {"H1": one_sided_rank_p(dk, "JPN", True),
           "H2": one_sided_rank_p(share(d, "E018", 1), "JPN", False),
           "H3": one_sided_rank_p(share(d, "E012", 1), "JPN", False),
           "H4": one_sided_rank_p(share(d, "E069_01", 4), "JPN", True)}
    ten = [c for c in items if X[c].max() == 10 and (X[c] > 0).any() and X[c][X[c] > 0].nunique() >= 6]
    sds = {}
    for c in ten:
        t = d[["COUNTRY_ALPHA", "S017", c]]; t = t[t[c] > 0]
        g = t.groupby("COUNTRY_ALPHA")
        if g.ngroups < 30 or "JPN" not in g.groups: continue
        m = (t.S017 * t[c]).groupby(t.COUNTRY_ALPHA).sum() / g.S017.sum()
        v = (t.S017 * (t[c] - t.COUNTRY_ALPHA.map(m)) ** 2).groupby(t.COUNTRY_ALPHA).sum() / g.S017.sum()
        sds[c] = np.sqrt(v)
    S = pd.DataFrame(sds)
    S = S[S.notna().mean(axis=1) > 0.5]
    out["H5"] = one_sided_rank_p(S.rank(pct=True).mean(axis=1), "JPN", False)
    print(f"第{w}波: 国数 {d.COUNTRY_ALPHA.nunique()}、H1の項目 {len(keep)}、H5の10段階項目 {S.shape[1]}")
    for h, (k, n, p) in out.items():
        print(f"  {h}: 日本と同じかより極端な国 {k}/{n}  p={p:.3f}")
    res[w] = out
print("判定(両方の波でp<=0.05):")
for h in ["H1", "H2", "H3", "H4", "H5"]:
    ps = [res[w][h][2] for w in res]
    print(f"  {h}: {'確認' if len(ps) == 2 and max(ps) <= 0.05 else '確認されず'}  p={['%.3f' % p for p in ps]}")
