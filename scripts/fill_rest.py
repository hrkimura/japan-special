"""分析W: 図1の残りの空欄(統合A・Bの記録、GPSの記録とPCA、尺度得点のマハラノビス距離、ISSPの尺度得点でのLiNGAM)。"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import complete_matrix, loo_mahalanobis, rank_p
from core import country_level_test

COLS = ["データ", "方法", "順位", "単位の数", "p"]


def records(W, target, tail=True):
    """W: 国×指標。1位・最下位の割合(と上下2.5%に入る割合)の日本の順位。"""
    _, out = country_level_test(W.T, target, tail_frac=0.025, min_n=1, keep_frac=0.5)
    keys = [("record", "1位・最下位の割合")] + ([("tail", "上下の数%に入る割合")] if tail else [])
    return [(name, out[k][0], out[k][1], out[k][2]) for k, name in keys]


def record_tail_corr(W):
    """W: 国×指標。国ごとの「1位・最下位の割合」と「上下2.5%に入る割合」の順位相関。"""
    from core import count_extremes
    rec, tail = count_extremes(W.T, 0.025)
    return rec.rank().corr(tail.rank())


def mahalanobis(F, target):
    r, p = rank_p(loo_mahalanobis(F), target)
    return [("マハラノビス距離", r, len(F), p)]


def issp_scales(path):
    """ISSPの国×指標から、分析Nと同じ手順で尺度得点を作る。"""
    from issp_analysis import issp_indicators
    from within_lingam import build_scales
    I = issp_indicators(path)[0].T
    Z = complete_matrix(I, list(I.index))
    _, F, _, lines = build_scales("ISSP", Z)
    return F, lines


def main():
    import fill_matrix as T
    import integrated as M
    rows = []

    def add(name, res):
        for r in res:
            rows.append((name,) + tuple(r))
            print(name, r, flush=True)

    for name, blocks, cs in [("統合A", M.TIERS["A"], M.COUNTRIES), ("統合B", M.TIERS["B"], M.WVS_C)]:
        raw = {}

        def keep_raw(X):
            raw["X"] = X
            return X.fillna(X.median())
        Z, _ = M.build(blocks, cs, fill=keep_raw)
        add(name, records(raw["X"][Z.columns], "JPN"))
        add(name, mahalanobis(pd.read_csv(f"results/integrated_{name[-1]}_blockscores.csv", index_col=0), "JPN"))
    g = pd.read_stata("data/gps/country.dta").set_index("isocode")
    G = g[["patience", "risktaking", "posrecip", "negrecip", "altruism", "trust"]].dropna()
    Zg = (G - G.mean()) / G.std()
    rho = record_tail_corr(Zg)
    print(f"GPS: 1位・最下位の記録と上下2.5%の順位相関 {rho:.3f}", flush=True)
    add("GPS", records(Zg, "JPN", tail=rho < 0.95))
    add("GPS", T.run(Zg, "JPN", ["SD", "OD"]).drop(columns="国の数").assign(n=len(Zg))[["方法", "順位", "n", "p"]].values)
    for name, key in [("WDI", "wdi"), ("V-Dem", "vdem"), ("FAO", "fao"), ("WVS第7波", "wvs")]:
        add(name, mahalanobis(T.within(key), "JPN"))
    for name, path in [("ISSP 2021", "data/issp/ZA8000_v2-0-0.dta"), ("ISSP 2022", "data/issp/ZA10000_v2-0-0.dta")]:
        F, lines = issp_scales(path)
        print("\n".join(lines[:3]), flush=True)
        add(name, mahalanobis(F, "JP"))
        R = T.run(None, "JP", ["LiNGAM"], F)
        add(name, R[["方法", "順位", "国の数", "p"]].values)
    pd.DataFrame(rows, columns=COLS).to_csv("results/fill_rest.csv", index=False)


if __name__ == "__main__":
    main()
