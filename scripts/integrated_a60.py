"""分析Y: 統合Aの5ブロックを、統合Bと同じ60か国で計算する(比べる国の効果と、価値観を足した効果を分ける)。"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import block_scores, combined_rank_p, loo_mahalanobis, rank_p

TARGET = "JPN"
M4 = ["PCA 主成分空間での距離", "PCA 直交距離", "LOF", "カーネルPCA 再構成誤差"]


def summarize(S, target):
    """方法ごとの target の順位・単位の数・p の表と、分析Xの総合点での順位、分析Mの方法(LiNGAMを除く4つ)の順位の平均による (順位, p)。"""
    from ranking import composite
    rows = []
    for m, s in S.items():
        s = s.dropna()
        r, p = rank_p(s, target)
        rows.append((m, r, len(s), p))
    T = pd.DataFrame(rows, columns=["方法", "順位", "単位の数", "p"])
    R = composite(S)
    comp = int(R.index.get_loc(target)) + 1, len(R)
    k, p, _ = combined_rank_p(pd.DataFrame({m: S[m] for m in M4}).dropna(), target)
    return T, comp, (k, p)


def main():
    import fill_matrix as F
    import integrated as M
    from ranking import country_records
    raw = {}

    def keep_raw(X):
        raw["X"] = X
        return X.fillna(X.median())
    Z, owner = M.build(M.TIERS["A"], M.WVS_C, fill=keep_raw)
    print(f"A60: 国 {len(Z)}、指標 {Z.shape[1]}", flush=True)
    S = country_records(raw["X"][Z.columns], TARGET)
    S.update(F.scores(Z, ["SD", "OD", "KPCA", "LOF"]))
    S["マハラノビス距離"] = loo_mahalanobis(block_scores(Z, owner, M.TIERS["A"]))
    T, comp, m5 = summarize(S, TARGET)
    print(T.to_string(index=False), flush=True)
    print(f"総合点(分析Xと同じ): 日本 {comp[0]}/{comp[1]}", flush=True)
    print(f"4つの方法の順位の平均(分析Mの検定からLiNGAMを除いたもの): 日本 {m5[0]}/{len(Z)}、p={m5[1]:.3f}", flush=True)
    T.to_csv("results/integrated_a60.csv", index=False)


if __name__ == "__main__":
    main()
