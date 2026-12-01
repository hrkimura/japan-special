"""分析AF: WVS第7波で、質問ごとの重みを揃えた版の平均順位(k択の質問がk倍の重みを持たないようにする)。"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import at_least  # noqa: E402

TARGET = "JPN"


def question_of(indicator):
    """"Q45=1" や "Q12:mean" → "Q45"、"Q12"。"""
    return re.split(r"[=:]", indicator)[0]


def question_sizes(indicators):
    """各指標について、同じ質問から作った指標の数 k。"""
    q = pd.Series([question_of(i) for i in indicators], index=indicators)
    return q.map(q.value_counts())


def weighted_extremes(W, w, tail_frac):
    """W: 指標×国、w: 指標の重み。1位・最下位(同点は 1/k ずつ分ける)と、上下 tail_frac に入る記録を
    重み付きで数え、値のある指標の重みの合計で割る(core.count_extremes の重み付き版)。"""
    rec = pd.Series(0.0, index=W.columns)
    tail = pd.Series(0.0, index=W.columns)
    avail = pd.Series(0.0, index=W.columns)
    for ind, s in W.iterrows():
        s = s.dropna()
        if s.empty:
            continue
        for top in (s[s == s.max()].index, s[s == s.min()].index):
            rec[top] += w[ind] / len(top)
        rh = s.rank(ascending=False, method="max")
        rl = s.rank(method="max")
        k = tail_frac * len(s)
        tail[s.index[(rh <= k) | (rl <= k)]] += w[ind]
        avail[s.index] += w[ind]
    return rec / avail, tail / avail


def weight_columns(Z, k):
    """標準化済みの国×指標 Z の各列に 1/√k を掛ける(1つの質問の分散の合計が1になる)。"""
    return Z * (1 / np.sqrt(k.reindex(Z.columns)))


def japan_rank(s, target=TARGET):
    return int(at_least(s, s[target]).sum())


def main():
    import fill_matrix as F
    from ranking import composite, saved
    from analysis_utils import loo_mahalanobis
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0)
    k = question_sizes(W.index)
    rec, tail = weighted_extremes(W, 1 / k, 0.05)
    keep = W.notna().sum() >= 0.5 * len(W)
    S0 = saved("WVS第7波")
    S0.update(F.scores(F.prep(W.T), ["SD", "OD", "KPCA", "LOF"]))
    S0["マハラノビス距離"] = loo_mahalanobis(F.within("wvs"))
    Z = F.prep(W.T)
    S1 = {"1位・最下位の割合": rec[keep], "上下の数%に入る割合": tail[keep], "平均の隔たり": S0["平均の隔たり"]}
    S1.update(F.scores(weight_columns(Z, k), ["SD", "OD", "KPCA", "LOF"]))
    S1["マハラノビス距離"] = S0["マハラノビス距離"]
    rows = []
    for m in S1:
        rows.append((m, japan_rank(S0[m].dropna()), japan_rank(S1[m].dropna()), len(S1[m].dropna())))
    for name, S in [("元の版", S0), ("質問の重みを揃えた版", S1)]:
        R = composite(S)
        rows.append((f"平均順位({name})", "", japan_rank(-R["総合点"]), len(R)))
        print(f"{name}: 平均順位の上位6", ", ".join(R.index[:6]), flush=True)
    T = pd.DataFrame(rows, columns=["方法", "元の版", "重みを揃えた版", "単位の数"])
    print(T.to_string(index=False))
    print("指標の数", len(W), "質問の数", k.index.map(question_of).nunique(), "k の分布", k.value_counts().to_dict())
    T.to_csv("results/wvs_question_weight.csv", index=False)


if __name__ == "__main__":
    main()
