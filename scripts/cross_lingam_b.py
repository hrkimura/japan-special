"""分析Z: 価値観を含むカテゴリ間の因果探索。各カテゴリの尺度を2つに絞り(体格は1因子)、分析Oと同じ手順で推定する。"""
import os
import sys
from multiprocessing import Pool

import lingam
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import lingam_prior, robust_edges

SEL = {"wdi": ["F1", "F3"], "vdem": ["F1", "F2"], "fao": ["F3", "F5"], "wvs": ["F1", "F3"], "geo": ["F1", "F2"]}
SEEDS, NBOOT = range(5), 1000


def body_factor(B):
    """男女別の肥満・低体重を標準化し、1因子の因子分析の得点(肥満の負荷量が正になる向き)。4変数では2因子は識別できない。"""
    from sklearn.decomposition import FactorAnalysis
    Z = (B - B.mean()) / B.std()
    fa = FactorAnalysis(n_components=1, random_state=0).fit(Z.values)
    sign = np.sign(fa.components_[0][list(B.columns).index("obese_Women")])
    return pd.DataFrame({"body:size": sign * fa.transform(Z.values)[:, 0]}, index=B.index)


def assemble(parts):
    """カテゴリごとの表を、全てに値のある国だけで横に並べて標準化する。"""
    F = pd.concat(parts, axis=1, join="inner").dropna()
    return (F - F.mean()) / F.std()


def load():
    parts = [pd.read_csv(f"results/within_{k}_factors.csv", index_col=0)[c].add_prefix(k + ":") for k, c in SEL.items()]
    parts.append(body_factor(pd.read_csv("results/within_body_factors.csv", index_col=0)))
    return assemble(parts)


def boot(args):
    X, cols, s = args
    np.random.seed(s)
    m = lingam.DirectLiNGAM(random_state=s, prior_knowledge=lingam_prior(cols))
    return m.bootstrap(X, n_sampling=NBOOT).get_probabilities(min_causal_effect=0.1)


def main():
    F = load()
    cols = list(F.columns)
    print(f"国 {len(F)}、変数 {len(cols)}: {', '.join(cols)}", flush=True)
    m = lingam.DirectLiNGAM(prior_knowledge=lingam_prior(cols)).fit(F.values)
    print("順序:", " → ".join(cols[i] for i in m.causal_order_), flush=True)
    with Pool(5) as pool:
        P = np.array(pool.map(boot, [(F.values, cols, s) for s in SEEDS]))
    e = robust_edges(P, cols, m.adjacency_matrix_)
    e.to_csv("results/cross_b_edges.csv", index=False)
    ok = e[e.p_min >= 0.8]
    print(f"出現確率0.5以上の辺 {len(e)}本、確かな辺 {len(ok)}本", flush=True)
    for _, r in e.iterrows():
        print(f"  {r.cause} → {r.effect}: {r.p_min:.3f}〜{r.p_max:.3f} 係数 {r.coef:+.2f}{' (確か)' if r.p_min >= 0.8 else ''}",
              flush=True)


if __name__ == "__main__":
    main()
