import sys

import lingam
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import FactorAnalysis

import integrated as I
from analysis_utils import complete_matrix, parallel_k, robust_edges, scale_scores

SEEDS, NBOOT, THR = range(5), 1000, 0.8
TAG = {"V-Dem": "vdem", "体格": "body", "地形": "geo"}


def complete(b):
    return complete_matrix(I.BLOCKS[b], I.COUNTRIES)


def build_scales(b, Z=None):
    """カテゴリ b(または補完済みの国×指標 Z)の尺度得点(標準化済み)、負荷量、説明の行を返す。ブートストラップは含まない。"""
    rng = np.random.default_rng(0)
    Z = complete(b) if Z is None else Z
    lines = [f"==== {b}: 国 {len(Z)}、指標 {Z.shape[1]}"]
    load = None
    if Z.shape[1] <= 6:
        F = Z.copy()
        lines.append("  因子分析なし(変数をそのまま使う)")
    else:
        k, kraw = parallel_k(Z, rng)
        fa = FactorAnalysis(n_components=k, rotation="varimax", random_state=0).fit(Z.values)
        load = pd.DataFrame(fa.components_.T, index=Z.columns, columns=[f"F{j + 1}" for j in range(k)])
        lines.append(f"  平行分析の因子数 {kraw} → 使う因子数 {k}")
        F, n = scale_scores(Z, load)
        lines += [f"  {c} の尺度: 指標 {v}個" for c, v in n.items()]
        C = F.corr().values
        lines.append(f"  尺度どうしの相関の絶対値: 最大 {np.abs(C[np.triu_indices(len(C), 1)]).max():.2f}")
        for c in load.columns:
            l = load[c].sort_values()
            lines.append(f"  {c} 正: " + " / ".join(f"{i}({l[i]:+.2f})" for i in l.index[::-1][:6]))
            lines.append(f"  {c} 負: " + " / ".join(f"{i}({l[i]:+.2f})" for i in l.index[:4]))
            if c in F:
                j = F[c].sort_values()
                lines.append(f"     得点の高い国: {', '.join(j.index[::-1][:5])}  低い国: {', '.join(j.index[:5])}")
    F = (F - F.mean()) / F.std()
    return Z, F, load, lines


def run(b):
    Z, F, load, lines = build_scales(b)
    for c in F.columns:
        sw = stats.shapiro(F[c]).pvalue
        lines.append(f"  正規性 {c}: Shapiro p={sw:.3g}、歪度 {stats.skew(F[c]):+.2f}、尖度 {stats.kurtosis(F[c]):+.2f}")
    m = lingam.DirectLiNGAM(random_state=0).fit(F.values)
    cols = list(F.columns)
    lines.append("  順序: " + " → ".join(cols[i] for i in m.causal_order_))
    P = []
    for s in SEEDS:
        np.random.seed(s)
        P.append(lingam.DirectLiNGAM(random_state=s).bootstrap(F.values, n_sampling=NBOOT).get_probabilities(min_causal_effect=0.1))
    e = robust_edges(np.array(P), cols, m.adjacency_matrix_)
    for _, r in e.iterrows():
        lines.append(f"  {r.cause} → {r.effect}: 出現確率 {r.p_min:.3f}〜{r.p_max:.3f} 係数 {r.coef:+.2f} {'確か' if r.p_min >= THR else ''}")
    lines.append(f"  確かな辺: {int((e.p_min >= THR).sum())}本")
    tag = TAG.get(b, b.lower())
    e.to_csv(f"results/within_{tag}_edges.csv", index=False)
    F.to_csv(f"results/within_{tag}_factors.csv")
    if load is not None:
        load.to_csv(f"results/within_{tag}_loadings.csv")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run(sys.argv[1]), flush=True)
