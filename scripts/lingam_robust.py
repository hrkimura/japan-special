import lingam
import numpy as np
import pandas as pd

SEEDS = range(5)
N = 1000
THR = 0.8

for path, label in [("results/lingam_vars.csv", "H: WVS7×WDI(8変数)"),
                    ("results/integrated_A_blockscores.csv", "M 層A(5ブロック)"),
                    ("results/integrated_B_blockscores.csv", "M 層B(6ブロック)")]:
    F = pd.read_csv(path, index_col=0)
    cols = list(F.columns)
    P = []
    for s in SEEDS:
        np.random.seed(s)
        bs = lingam.DirectLiNGAM(random_state=s).bootstrap(F.values, n_sampling=N)
        P.append(bs.get_probabilities(min_causal_effect=0.1))
    P = np.array(P)
    lo, hi = P.min(0), P.max(0)
    print(f"==== {label}: 国={len(F)}, 再標本化{N}回×種{len(SEEDS)}通り")
    rows = [(cols[j], cols[i], lo[i, j], hi[i, j]) for i in range(len(cols)) for j in range(len(cols)) if hi[i, j] >= 0.5]
    for a, b, l, h in sorted(rows, key=lambda r: -r[2]):
        mark = "確か" if l >= THR else ""
        print(f"  {a} → {b}: 出現確率 {l:.3f}〜{h:.3f} {mark}")
    print(f"  確かな辺(全ての種で{THR}以上): {sum(r[2] >= THR for r in rows)}本")
    pd.DataFrame(rows, columns=["cause", "effect", "p_min", "p_max"]).to_csv(
        path.replace(".csv", "_robust_edges.csv"), index=False)
