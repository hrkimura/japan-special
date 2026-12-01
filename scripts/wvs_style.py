import json, re, sys
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
cb = json.load(open("results/wvs_codebook.json"))
W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0)
NEU = re.compile(r"neither|don't mind|hard to say|neutral|both|depends|other answer", re.I)
def catlab(ind):
    if "=" not in ind: return ""
    q, v = ind.split("="); return cb.get(q, {}).get("cats", {}).get(v, "")
neutral = [i for i in W.index if NEU.search(catlab(i))]
print("中立の選択肢の指標:", len(neutral), "例:", [f"{i}[{catlab(i)}]" for i in neutral[:5]])
t = pd.read_csv("results/wvs_japan_indicators.csv")
rec = t[(t.rank_top == 1) | (t.rank_bottom == 1)]
print("日本の記録のうち中立の選択肢:", rec.indicator.isin(neutral).sum(), "/", len(rec))
def c1(M):
    rec = pd.Series(0.0, index=M.columns)
    for _, s in M.iterrows():
        s = s.dropna()
        if (s == s.max()).sum() == 1: rec[s.idxmax()] += 1
        if (s == s.min()).sum() == 1: rec[s.idxmin()] += 1
    f = (rec / M.notna().sum()).sort_values(ascending=False)
    r = int((f >= f["JPN"]).sum())
    return r, len(f), ", ".join(f"{c}:{v:.3f}" for c, v in f.head(6).items())
print("C1 中立を除く:", c1(W.drop(index=neutral)))
qs_neu = {i.split("=")[0] for i in neutral}
print("C1 中立の選択肢を持つ質問ごと除く:", c1(W[[i.split("=")[0].split(":")[0] not in qs_neu for i in W.index]]))

items = [c for c in pd.read_csv(sys.argv[1], nrows=0).columns if re.fullmatch(r"Q\d+", c) and int(c[1:]) <= 259]
df = pd.read_csv(sys.argv[1], usecols=["B_COUNTRY_ALPHA"] + items, low_memory=False)
X = df[items].apply(pd.to_numeric, errors="coerce")
asked = X.notna() & (X != -4) & (X != -5) & (X != -3)
dk = (X == -1).where(asked).groupby(df.B_COUNTRY_ALPHA).mean().mean(axis=1).sort_values(ascending=False)
print(f"「分からない」率: 日本 {dk['JPN']:.3f} 順位 {int((dk >= dk['JPN']).sum())}/{len(dk)} 上位:", ", ".join(f"{c}:{v:.3f}" for c, v in dk.head(5).items()))
ten = [q for q in items if X[q].max() == 10 and X[q].min() >= -5]
Y = X[ten].where(X[ten] > 0)
mid = Y.isin([5, 6]).where(Y.notna()).groupby(df.B_COUNTRY_ALPHA).mean().mean(axis=1).sort_values(ascending=False)
ext = Y.isin([1, 10]).where(Y.notna()).groupby(df.B_COUNTRY_ALPHA).mean().mean(axis=1).sort_values()
print(f"10段階尺度({len(ten)}問)で5・6を選ぶ率: 日本 {mid['JPN']:.3f} 順位 {int((mid >= mid['JPN']).sum())}/66 上位:", ", ".join(f"{c}:{v:.3f}" for c, v in mid.head(5).items()))
print(f"両端(1・10)を選ぶ率の低さ: 日本 {ext['JPN']:.3f} 低い方から {int((ext <= ext['JPN']).sum())}/66 :", ", ".join(f"{c}:{v:.3f}" for c, v in ext.head(5).items()))

Wn = W.drop(index=neutral).T
Wn = Wn.loc[:, Wn.isna().mean() <= 0.1]; Xn = Wn.fillna(Wn.median()); Xn = Xn.loc[:, Xn.std() > 0]
Z = (Xn - Xn.mean()) / Xn.std()
OD = {}
for c in Z.index:
    tr = Z.drop(index=c); mu = tr.mean(); p = PCA(5).fit(tr - mu); x = (Z.loc[c] - mu).values
    OD[c] = np.linalg.norm(x - p.inverse_transform(p.transform(x[None]))[0])
o = pd.Series(OD).sort_values(ascending=False)
print("中立を除いたD1-OD: 日本", int((o >= o["JPN"]).sum()), "/66")
