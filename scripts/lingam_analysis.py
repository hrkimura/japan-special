import sys
import numpy as np, pandas as pd
import lingam

from core import one_sided_rank_p

W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T
wv = pd.DataFrame({"religion": W["Q164:mean"], "trust": W["Q57=1"], "authority_good": W["Q45=1"], "fight_yes": W["Q151=1"]})
d = pd.read_csv("data/wdi/WDICSV.csv", usecols=["Country Code", "Indicator Code"] + [str(y) for y in range(2015, 2025)])
codes = {"NY.GDP.PCAP.PP.KD": "log_gdp", "SP.DYN.LE00.IN": "life_exp", "SP.DYN.TFRT.IN": "fertility", "SP.POP.65UP.TO.ZS": "aged65"}
d = d[d["Indicator Code"].isin(codes)]
wd = d.set_index(["Country Code", "Indicator Code"]).ffill(axis=1).iloc[:, -1].unstack().rename(columns=codes)
wd["log_gdp"] = np.log(wd.log_gdp)
X = wd.join(wv, how="inner").dropna()
X = X[["log_gdp", "life_exp", "fertility", "aged65", "religion", "trust", "authority_good", "fight_yes"]]
print("国数", len(X), "日本あり", "JPN" in X.index)
Z = (X - X.mean()) / X.std()
Z.to_csv("results/lingam_vars.csv")
cols = list(Z.columns)

m = lingam.DirectLiNGAM(random_state=0).fit(Z.values)
print("因果の順序:", " → ".join(cols[i] for i in m.causal_order_))
B = pd.DataFrame(m.adjacency_matrix_, index=cols, columns=cols)
print("係数(行=結果, 列=原因, |b|>0.1):")
for r in cols:
    for c in cols:
        if abs(B.loc[r, c]) > 0.1:
            print(f"  {c} → {r}: {B.loc[r, c]:+.2f}")
np.random.seed(0)
bs = lingam.DirectLiNGAM(random_state=0).bootstrap(Z.values, n_sampling=200)
prob = bs.get_probabilities(min_causal_effect=0.1)
print("ブートストラップで出現確率0.5以上の辺:")
for i in range(len(cols)):
    for j in range(len(cols)):
        if prob[i, j] >= 0.5:
            print(f"  {cols[j]} → {cols[i]}: {prob[i, j]:.2f}")

score, plain, resid_jp = {}, {}, None
for c in Z.index:
    tr = Z.drop(index=c)
    mu = tr.mean().values
    mm = lingam.DirectLiNGAM(random_state=0).fit(tr.values - mu)
    Bc = mm.adjacency_matrix_
    E = (tr.values - mu) - (tr.values - mu) @ Bc.T
    sd = E.std(axis=0, ddof=1)
    e = ((Z.loc[c].values - mu) - Bc @ (Z.loc[c].values - mu)) / sd
    score[c] = np.sqrt(np.mean(e ** 2))
    plain[c] = np.sqrt(np.mean(((Z.loc[c].values - mu) / tr.std().values) ** 2))
    if c == "JPN":
        resid_jp = pd.Series(e, index=cols)
score, plain = pd.Series(score), pd.Series(plain)
k, n, p = one_sided_rank_p(score, "JPN", True)
print(f"主要検定: 外生的な誤差のスコア 日本 {score['JPN']:.2f}、{k}/{n}、p={p:.3f}  上位:",
      ", ".join(f"{c}:{v:.2f}" for c, v in score.sort_values(ascending=False).head(6).items()))
k2, n2, p2 = one_sided_rank_p(plain, "JPN", True)
print(f"比較: 単純な距離 日本 {plain['JPN']:.2f}、{k2}/{n2}、p={p2:.3f}")
print("日本の外生的な誤差(標準化):", resid_jp.round(2).to_dict())
