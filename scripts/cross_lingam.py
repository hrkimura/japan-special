import sys

import lingam
import numpy as np
import pandas as pd

from analysis_utils import lingam_prior as prior

KS = ["wdi", "vdem", "fao", "body", "geo"]


def load(ks=KS, body1=False):
    """body1: 体格を男女別の4変数ではなく1因子の得点にする(分析Oの計算し直し)。"""
    parts = []
    for k in ks:
        F = pd.read_csv(f"results/within_{k}_factors.csv", index_col=0)
        if k == "body" and body1:
            from cross_lingam_b import body_factor
            parts.append(body_factor(F))
        else:
            parts.append(F.add_prefix(k + ":"))
    F = pd.concat(parts, axis=1, join="inner")
    return (F - F.mean()) / F.std()


if __name__ == "__main__":
    F = load(body1=True)
    cols = list(F.columns)
    if sys.argv[1] == "full":
        m = lingam.DirectLiNGAM(prior_knowledge=prior(cols)).fit(F.values)
        pd.DataFrame(m.adjacency_matrix_, index=cols, columns=cols).to_csv("results/cross_full_B.csv")
        print("国", len(F), "変数", len(cols))
        print("順序:", " → ".join(cols[i] for i in m.causal_order_))
    else:
        s = int(sys.argv[1])
        np.random.seed(s)
        bs = lingam.DirectLiNGAM(random_state=s, prior_knowledge=prior(cols)).bootstrap(F.values, n_sampling=1000)
        np.save(f"results/cross_prob_seed{s}.npy", bs.get_probabilities(min_causal_effect=0.1))
        print("done", s)
