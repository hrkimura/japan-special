import numpy as np
import pandas as pd

from analysis_utils import robust_edges
from cross_lingam import load

F = load(body1=True)
cols = list(F.columns)
P = np.array([np.load(f"results/cross_prob_seed{s}.npy") for s in range(5)])
B = pd.read_csv("results/cross_full_B.csv", index_col=0).values
e = robust_edges(P, cols, B)
e.to_csv("results/cross_edges.csv", index=False)
ok = e[e.p_min >= 0.8]
print(f"国 {len(F)}、変数 {len(cols)}、出現確率0.5以上の辺 {len(e)}本、確かな辺 {len(ok)}本")
cross = ok[ok.cause.str.split(":").str[0] != ok.effect.str.split(":").str[0]]
print(f"うちカテゴリをまたぐ確かな辺 {len(cross)}本")
for _, r in ok.iterrows():
    tag = "(またぐ)" if r.cause.split(":")[0] != r.effect.split(":")[0] else ""
    print(f"  {r.cause} → {r.effect}: {r.p_min:.3f}〜{r.p_max:.3f} 係数 {r.coef:+.2f} {tag}")
