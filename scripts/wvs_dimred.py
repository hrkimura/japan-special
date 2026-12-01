import json
import numpy as np, pandas as pd
from core import one_sided_rank_p
from sklearn.decomposition import PCA, FactorAnalysis
from analysis_utils import lof_scores
from statsmodels.stats.multitest import multipletests

W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T
W = W.loc[:, W.isna().mean() <= 0.10]
X = W.fillna(W.median())
X = X.loc[:, X.std() > 0]
Z = (X - X.mean()) / X.std()
cs = list(Z.index)
print("行列", Z.shape)
cb = json.load(open("results/wvs_codebook.json"))


def label(ind):
    q, rest = (ind.split("=") + [None])[:2] if "=" in ind else (ind.split(":")[0], None)
    e = cb.get(q, {})
    return f"{ind} {e.get('label','')[:55]}" + (f" [{e.get('cats',{}).get(rest, rest)}]" if rest else "")


def rank_report(name, s, high=True):
    s = s.sort_values(ascending=not high)
    r, n, p = one_sided_rank_p(s, "JPN", high)
    print(f"{name}: 日本 {r}/{n} (p={p:.3f}) 上位: " + ", ".join(f"{c}:{v:.2f}" for c, v in s.head(6).items()))
    return p


K = 5
SD, OD = {}, {}
for c in cs:
    tr = Z.drop(index=c)
    mu = tr.mean()
    p = PCA(n_components=K, svd_solver="full").fit(tr - mu)
    x = (Z.loc[c] - mu).values
    t = p.transform(x[None])[0]
    SD[c] = np.sqrt((t ** 2 / p.explained_variance_).sum())
    OD[c] = np.linalg.norm(x - p.inverse_transform(t[None])[0])
ps = {}
ps["D1-SD"] = rank_report("D1 score distance", pd.Series(SD))
ps["D1-OD"] = rank_report("D1 orthogonal distance", pd.Series(OD))
ps["D3-LOF"] = rank_report("D3 LOF", lof_scores(pd.DataFrame(np.asarray(Z), index=cs), 5))
adj = multipletests(list(ps.values()), method="holm")[1]
print("Holm補正後:", {k: round(v, 3) for k, v in zip(ps, adj)})

p = PCA(n_components=10, svd_solver="full").fit(Z)
T = pd.DataFrame(p.transform(Z), index=cs)
print("寄与率(%):", np.round(p.explained_variance_ratio_[:6] * 100, 1))
for j in range(4):
    load = pd.Series(p.components_[j], index=Z.columns)
    print(f"PC{j+1}: 日本の順位 高い方から{int(T[j].rank(ascending=False)['JPN'])}/66  両端: "
          f"{', '.join(T[j].sort_values().index[:3])} … {', '.join(T[j].sort_values().index[-3:])}")
    for ind in load.abs().sort_values(ascending=False).index[:4]:
        print(f"    {load[ind]:+.3f} {label(ind)}")
T.to_csv("results/wvs_pca_scores.csv")

fa = FactorAnalysis(n_components=5, rotation="varimax").fit(Z)
F = pd.DataFrame(fa.transform(Z), index=cs)
pf = []
for j in range(5):
    load = pd.Series(fa.components_[j], index=Z.columns)
    rh = F[j].rank(ascending=False)["JPN"]; rl = F[j].rank()["JPN"]
    pf.append(min(1, 2 * min(rh, rl) / 66))
    print(f"因子{j+1}: 日本 高い方から{int(rh)}/66 両側p={pf[-1]:.3f}")
    for ind in load.abs().sort_values(ascending=False).index[:3]:
        print(f"    {load[ind]:+.3f} {label(ind)}")
print("因子のBY補正後q:", np.round(multipletests(pf, method="fdr_by")[1], 3))
