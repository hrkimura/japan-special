"""分析AV: 各国の人が大事にする分野の重み(OECD Better Life Index の利用者の回答)で採点すると、自国は上位か。
その位置は「自国は他の多くの国より良い国だ」(ISSP 2013 V20)への賛成と連動するか。"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from issp_ni_explain import loo_residual, v20_iso3

DIR = "data/oecd_bli"


def read_weights(path):
    """国×分野の重み(各国で合計1に直す)と回答者の数。TOTAL の行は除く。"""
    w = pd.read_csv(path, sep="\t", index_col=0).drop(index="TOTAL")
    n = w.pop("numResponses")
    return w.div(w.sum(axis=1), axis=0), n


def topic_scores(norm, dims):
    """正規化した指標(「~」付きは推計値、数として読む)から、分野ごとの指標の平均。"""
    x = norm.apply(lambda c: pd.to_numeric(c.astype(str).str.lstrip("~")))
    return pd.DataFrame({d["id"]: x[d["indicators"]].mean(axis=1) for d in dims})


def own_position(W, S):
    """各国 c について、c の重みで S の全ての国を採点したときの c の位置((N−順位)/(N−1)、1が最上位)と順位。"""
    pos, rank = {}, {}
    for c in S.index:
        score = S[W.columns] @ W.loc[c]
        rank[c] = int((score > score[c]).sum()) + 1
        pos[c] = (len(S) - rank[c]) / (len(S) - 1)
    return pd.Series(pos), pd.Series(rank)


def main():
    W, n = read_weights(f"{DIR}/stats_country.tsv")
    norm = pd.read_csv(f"{DIR}/indicators_normalised_2019.csv", sep="\t", index_col=0)
    dims = json.load(open(f"{DIR}/structure.json"))["dimensions"]
    S = topic_scores(norm, dims)
    y = v20_iso3()
    common = sorted(set(y.index) & set(S.index) & set(W.index))
    S, W, y = S.loc[common], W.loc[common], y[common]
    print(f"[AV] 国 {len(common)}: {common}")
    print(f"  日本の回答者 {n['JPN']}、各国の回答者の最小 {n[common].min()}({n[common].idxmin()})")
    print("  重みの国の間の SD(分野ごと):", W.std().round(4).to_dict())
    out = []
    eq = pd.DataFrame(1 / W.shape[1], index=W.index, columns=W.columns)
    for name, ww in [("自国の重み", W), ("同じ重み", eq)]:
        pos, rank = own_position(ww, S)
        o = pos.index != "JPN"
        rho = pos[o].corr(y[o], method="spearman")
        r, sd, ratio = loo_residual(y, pos.to_frame(), "JPN")
        v1 = ("連動している" if rho >= 0.4 else "連動していない" if rho <= 0.2 else "はっきりしない")
        v2 = "説明できる" if ratio < 2 else "説明できない"
        print(f"  {name}: 日本の順位 {rank['JPN']}/{len(common)}、相関(日本を除く) {rho:.2f} → {v1}; "
              f"日本の残差 {r:+.1f}、SD {sd:.1f}、比 {ratio:.2f} → {v2}")
        out += [(name, "日本の順位", rank["JPN"]), (name, "相関", rho), (name, "日本の残差", r), (name, "比", ratio)]
        if name == "自国の重み":
            score = S[W.columns] @ W.loc["JPN"]
            above = score[score > score["JPN"]].sort_values(ascending=False)
            print("  日本の重みで日本より上:", above.round(3).to_dict())
            t = pd.DataFrame({"自国の順位": rank, "賛成": y.round(1)}).sort_values("自国の順位")
            print(t.to_string())
            out += [(name, f"順位 {c}", rank[c]) for c in common]
    x = norm.apply(lambda c: pd.to_numeric(c.astype(str).str.lstrip("~")))
    for ind in ["HS_SFRH", "SW_LIFS", "HS_LEB"]:
        k = int((x[ind] > x.loc["JPN", ind]).sum()) + 1
        print(f"  {ind}: 日本 {k}/{x[ind].notna().sum()}位(BLI の全ての国)")
        out.append(("指標", f"{ind} 日本の順位", k))
    print("  日本の重み(大きい順):", W.loc["JPN"].sort_values(ascending=False).round(3).to_dict())
    pd.DataFrame(out, columns=["重み", "項目", "値"]).to_csv("results/bli_own_standard.csv", index=False)


if __name__ == "__main__":
    main()
