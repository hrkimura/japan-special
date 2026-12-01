import lingam
import pandas as pd

from analysis_utils import lingam_prior, loo_residual_scores, rank_p
from cross_lingam import load


def fit_with(cols):
    pk = lingam_prior(cols)
    return lambda X: lingam.DirectLiNGAM(random_state=0, prior_knowledge=pk).fit(X).adjacency_matrix_


if __name__ == "__main__":
    F = load()
    sc = loo_residual_scores(F, fit_with(list(F.columns)))
    sc.to_csv("results/cross_outlier_scores.csv", header=["score"])
    k, p = rank_p(sc, "JPN")
    print(f"国 {len(F)}、変数 {F.shape[1]}")
    print(f"日本のスコア {sc['JPN']:.3f}、順位 {k}/{len(sc)}、p={p:.3f}")
    print("上位:", ", ".join(f"{c} {v:.2f}" for c, v in sc.sort_values(ascending=False).head(8).items()))
