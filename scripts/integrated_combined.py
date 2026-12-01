import contextlib
import io
import sys

import pandas as pd
from statsmodels.stats.multitest import multipletests

import integrated as I
from analysis_utils import combined_rank_p, loo_residual_scores, rank_p
from cross_lingam import KS, load
from cross_outlier import fit_with

if __name__ == "__main__":
    MULTI = sys.argv[1:] == ["multi"]
    res = {}
    for tier, countries in [("A", I.COUNTRIES), ("B", [c for c in I.COUNTRIES if c in I.Ww.index])]:
        blocks = I.TIERS[tier]
        Z, owner = I.build(blocks, countries)
        S = pd.read_csv(f"results/integrated_{tier}_scores.csv", index_col=0)[["SD", "OD", "LOF", "KPCA"]]
        S.index.name = None
        if MULTI:
            F = load(KS if tier == "A" else KS + ["wvs"])
            F = F.loc[F.index.isin(S.index)]
            F = (F - F.mean()) / F.std()
            S = S.loc[F.index]
            S["LiNGAM"] = loo_residual_scores(F, fit_with(list(F.columns)))
            print(f"  LiNGAMの変数 {F.shape[1]}")
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                S["LiNGAM"] = I.lingam_scores(Z, owner, blocks, tier)
        S.to_csv(f"results/integrated_{tier}_allscores{'_multi' if MULTI else ''}.csv")
        print(f"==== 層{tier}: 国 {len(S)}")
        print("  各方法での日本の順位:", ", ".join(f"{c} {rank_p(S[c], 'JPN')[0]}" for c in S.columns))
        for how in ["mean", "min"]:
            k, p, s = combined_rank_p(S, "JPN", how)
            print(f"  {how}: 日本の値 {s['JPN']:.3f}、順位 {k}/{len(S)}、p={p:.3f}  上位: {', '.join(s.sort_values().index[:6])}")
            if how == "mean":
                res[tier] = p
    q = multipletests(list(res.values()), method="holm")[1]
    print("主の2検定のHolm補正:", ", ".join(f"層{t} p={p:.3f} → {v:.3f}" for (t, p), v in zip(res.items(), q)))
