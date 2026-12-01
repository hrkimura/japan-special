"""分析AA: 変数を国どうしで独立に並べ替えたデータで、再標本化の出現確率がどこまで高くなるかを調べ、
偶然の辺が平均1本未満になる閾値を、データの大きさごとに決める(探索的)。"""
import os
import sys
from multiprocessing import Pool

import lingam
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import lingam_prior

NPERM, NBOOT = 20, 1000
GRID = np.round(np.arange(0.50, 1.001, 0.01), 2)


def permute_columns(X, rng):
    """各列を独立に並べ替える(列ごとの値の集まりは変えない)。"""
    return np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])


def threshold(P, grid=GRID):
    """P: 並べ替えごとの出現確率(回×結果×原因)。偶然の辺の数の平均が1本未満になる最小の閾値。"""
    for t in grid:
        if (P >= t).sum(axis=(1, 2)).mean() < 1:
            return float(t)
    return None


def null_probs(args):
    X, cols, r = args
    Xp = permute_columns(X, np.random.default_rng(r))
    np.random.seed(r)
    m = lingam.DirectLiNGAM(random_state=r, prior_knowledge=lingam_prior(cols))
    return m.bootstrap(Xp, n_sampling=NBOOT).get_probabilities(min_causal_effect=0.1)


def main():
    import cross_lingam as O
    import cross_lingam_b as Z
    for name, F, edges in [("分析Z(価値観を含む)", Z.load(), "results/cross_b_edges.csv"),
                           ("分析O(体格を1因子)", O.load(body1=True), "results/cross_edges.csv")]:
        cols = list(F.columns)
        with Pool(6) as pool:
            P = np.array(pool.map(null_probs, [(F.values, cols, r) for r in range(NPERM)]))
        tag = "b" if "Z" in name else "o"
        np.save(f"results/null_probs_{tag}.npy", P)
        t = threshold(P)
        counts = {float(g): float((P >= g).sum(axis=(1, 2)).mean()) for g in [0.5, 0.6, 0.7, 0.8]}
        print(f"== {name}: 国 {len(F)}、変数 {len(cols)}。閾値 {t}", flush=True)
        print("  偶然の辺の数の平均(閾値ごと):", {k: round(v, 2) for k, v in counts.items()}, flush=True)
        e = pd.read_csv(edges)
        ok = e[e.p_min >= t] if t is not None else e.iloc[:0]
        print(f"  閾値以上の辺 {len(ok)}本(うち0.8以上 {int((ok.p_min >= 0.8).sum())}本)", flush=True)
        for _, x in ok.iterrows():
            print(f"    {x.cause} → {x.effect}: {x.p_min:.3f}〜{x.p_max:.3f} 係数 {x.coef:+.2f}", flush=True)


if __name__ == "__main__":
    main()
