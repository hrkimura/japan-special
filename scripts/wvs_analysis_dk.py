import re, sys
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

from core import one_sided_rank_p

f = sys.argv[1]
cols = pd.read_csv(f, nrows=0).columns
items = [c for c in cols if re.fullmatch(r"Q\d+", c) and int(c[1:]) <= 259 and c != "Q223"]
df = pd.read_csv(f, usecols=["B_COUNTRY_ALPHA", "W_WEIGHT"] + items, low_memory=False)
df[items] = df[items].apply(pd.to_numeric, errors="coerce").where(lambda x: (x >= 0) | (x == -1))
C = "B_COUNTRY_ALPHA"
countries = sorted(df[C].unique())
print("国数", len(countries), "質問数", len(items), "回答者数", len(df))

ind = {}
dist_tables = {}
sd_tab = {}
for q in items:
    sub = df[[C, "W_WEIGHT", q]].dropna()
    if sub.empty or "JPN" not in set(sub[C]):
        continue
    vals = np.sort(sub[q].unique())
    tab = sub.groupby([C, q]).W_WEIGHT.sum().unstack(fill_value=0)
    tab = tab.div(tab.sum(axis=1), axis=0)
    if len(tab) < 40:
        continue
    dist_tables[q] = tab
    if 2 <= len(vals) <= 5:
        for v in vals:
            ind[f"{q}={int(v)}"] = tab[v]
    elif len(vals) >= 6:
        sub = sub[sub[q] >= 0]
        m = sub.assign(wx=sub.W_WEIGHT * sub[q]).groupby(C)[["wx", "W_WEIGHT"]].sum()
        mean = m.wx / m.W_WEIGHT
        ind[f"{q}:mean"] = mean
        sub = sub.join(mean.rename("mu"), on=C)
        v = (sub.W_WEIGHT * (sub[q] - sub.mu) ** 2).groupby(sub[C]).sum() / sub.W_WEIGHT.groupby(sub[C]).sum()
        sd_tab[q] = np.sqrt(v)
W = pd.DataFrame(ind).T
W = W[W["JPN"].notna()]
print("指標数", len(W), "(質問数", len(dist_tables), ")")
W.to_csv("results/wvs_country_indicators_dk.csv")

rec = pd.Series(0.0, index=W.columns); tail = rec.copy(); avail = W.notna().sum()
rows = []
for name, s in W.iterrows():
    s = s.dropna(); n = len(s)
    if (s == s.max()).sum() == 1: rec[s.idxmax()] += 1
    if (s == s.min()).sum() == 1: rec[s.idxmin()] += 1
    rh = s.rank(ascending=False, method="max"); rl = s.rank(method="max")
    k = 0.05 * n
    tail[s.index[(rh <= k) | (rl <= k)]] += 1
    rows.append((name, n, int(rh["JPN"]), int(rl["JPN"]), s["JPN"], s.median(), min(1, 2 * min(rh["JPN"], rl["JPN"]) / n)))


def report(label, score, higher_is_special=True):
    s = score.sort_values(ascending=not higher_is_special)
    k, n, p = one_sided_rank_p(s, "JPN", higher_is_special)
    print(f"{label}: 日本={s['JPN']:.4f} 順位={k}/{n}(同値を含む) p={p:.3f}  上位:",
          ", ".join(f"{c}:{v:.3f}" for c, v in s.head(8).items()))


report("C1 1位/最下位の割合", rec / avail)
report("C2 上下5%の割合", tail / avail)
t = pd.DataFrame(rows, columns=["indicator", "N", "rank_top", "rank_bottom", "JPN", "median", "p"])
t["q_BY"] = multipletests(t.p, method="fdr_by")[1]
t.sort_values("p").to_csv("results/wvs_japan_indicators_dk.csv", index=False)
print("C3 BYでq<0.05:", (t.q_BY < 0.05).sum(), " 最小p:", round(t.p.min(), 4))

cs = countries
D = pd.DataFrame(0.0, index=cs, columns=cs); Nn = pd.DataFrame(0, index=cs, columns=cs)
for q, tab in dist_tables.items():
    P = tab.values; idx = tab.index
    H = 1 - (P ** 2).sum(1)
    for i in range(len(idx)):
        pm = (P[i] + P) / 2
        HT = 1 - (pm ** 2).sum(1); HS = (H[i] + H) / 2
        g = np.where(HT > 0, (HT - HS) / HT, 0)
        D.loc[idx[i], idx] += g; Nn.loc[idx[i], idx] += 1
D = D / Nn.replace(0, np.nan)
D = D.mask(np.eye(len(cs), dtype=bool))
report("C4 他国への平均距離(G_ST)", D.mean(axis=1))
near = D["JPN"].sort_values()
print("  日本に近い国:", ", ".join(f"{c}:{v:.3f}" for c, v in near.head(6).items()),
      " 遠い国:", ", ".join(f"{c}:{v:.3f}" for c, v in near.tail(4).items()))

S = pd.DataFrame(sd_tab).T
S = S[S["JPN"].notna()]
report("C5 国内SDの平均順位(小さいほど同質)", S.rank(axis=1, pct=True).mean(), higher_is_special=False)
print("  C5の質問数", len(S))
