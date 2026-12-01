"""分析AE: 平均順位の重みを変えた感度分析。(a) ①〜④を等しく扱う平均、(b) カテゴリごとの平均の最小。"""
import os
import sys

import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import TIE_TOL  # noqa: E402

CAT = {"1位・最下位の割合": 1, "上下の数%に入る割合": 1, "値の珍しさ": 1,
       "平均の隔たり": 2, "平均の不一致率": 2, "PCA 主成分空間での距離": 2, "マハラノビス距離": 2,
       "PCA 直交距離": 3, "カーネルPCA 再構成誤差": 3, "LOF": 4}
JAPAN = {"JPN", "JP", "Japan", "jpn", "nucl1643", "Ed5", "SCCS117"}


def category_scores(R):
    """R: 単位×方法の順位の割合(小さいほど外れ)。値のある列だけで、カテゴリごとの平均を返す。"""
    cols = [c for c in R.columns if c in CAT and R[c].notna().any()]
    return pd.DataFrame({k: R[[c for c in cols if CAT[c] == k]].mean(axis=1)
                         for k in sorted({CAT[c] for c in cols})})


def stats(R):
    """(a) カテゴリの平均の平均、(b) カテゴリの平均の最小。どちらも小さいほど外れ。"""
    G = category_scores(R)
    return G.mean(axis=1), G.min(axis=1)


def rank_p_low(s, target):
    """target と同じかより小さい単位の数と、その割合。"""
    k = int((s <= s[target] + TIE_TOL).sum())
    return k, k / len(s)


def main():
    R = pd.read_csv("results/ranking.csv")
    rows = []
    for d, g in R.groupby("データ", sort=False):
        g = g.set_index("単位")
        t = next(u for u in g.index if u in JAPAN)
        a, b = stats(g)
        k0, p0 = rank_p_low(g["総合点"], t)
        ka, pa = rank_p_low(a, t)
        kb, pb = rank_p_low(b, t)
        rows.append((d, len(g), category_scores(g).shape[1], k0, p0, ka, pa, kb, pb))
    T = pd.DataFrame(rows, columns=["データ", "単位の数", "カテゴリの数", "全方法_順位", "全方法_p",
                                    "(a)_順位", "(a)_p", "(b)_順位", "(b)_p"])
    for c in ["全方法", "(a)", "(b)"]:
        T[f"{c}_Holm"] = multipletests(T[f"{c}_p"], method="holm")[1]
    T.to_csv("results/category_test.csv", index=False)
    print(T.round(3).to_string(index=False))



def pc1(R):
    """値のある列を標準化してPCA。第1主成分の得点(負荷量の和が正になる向きで、小さいほど外れ)、寄与率、負荷量。"""
    from sklearn.decomposition import PCA
    X = R[[c for c in R.columns if c in CAT and R[c].notna().all()]]
    Z = (X - X.mean()) / X.std(ddof=0)
    p = PCA(n_components=1).fit(Z.values)
    w = p.components_[0] * (1 if p.components_[0].sum() >= 0 else -1)
    return pd.Series(Z.values @ w, index=R.index), float(p.explained_variance_ratio_[0]), pd.Series(w, index=X.columns)


def main_pc1():
    R = pd.read_csv("results/ranking.csv")
    rows = []
    for d, g in R.groupby("データ", sort=False):
        g = g.set_index("単位")
        t = next(u for u in g.index if u in JAPAN)
        s, ev, w = pc1(g)
        k, p = rank_p_low(s, t)
        rows.append((d, len(g), k, p, ev, w.min(), w.max(), w.idxmax()))
    T = pd.DataFrame(rows, columns=["データ", "単位の数", "(c)_順位", "(c)_p", "寄与率", "負荷量_最小", "負荷量_最大", "最大の方法"])
    T["(c)_Holm"] = multipletests(T["(c)_p"], method="holm")[1]
    T.to_csv("results/category_test_pc1.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    main_pc1()
