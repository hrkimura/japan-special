"""分析T: 図1の「意味×データ×方法」の表の空欄を埋める。"""
import sys

import pandas as pd

sys.path.insert(0, "scripts")
from analysis_utils import lof_scores, loo_kpca_error, loo_pca_distances, loo_residual_scores, rank_p

K, KNN = 5, 5


def prep(X, fill=None):
    """国×指標: 欠損10%以下の指標、補完(fill を省くと中央値)、分散0を除き、標準化(WVSのD節と同じ)。"""
    X = X.loc[:, X.isna().mean() <= 0.10]
    X = fill(X) if fill else X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    return (X - X.mean()) / X.std()


def lingam_fit(X):
    import lingam
    return lingam.DirectLiNGAM(random_state=0).fit(X).adjacency_matrix_


def run(data, target, methods, lingam_vars=None):
    """data: 国×指標(標準化済み)。methods の各方法で target の順位とpを返す。"""
    rows = []
    for m, s in scores(data, methods, lingam_vars).items():
        r, p = rank_p(s, target)
        rows.append((m, r, len(s), p))
    return pd.DataFrame(rows, columns=["方法", "順位", "国の数", "p"])


def scores(data, methods, lingam_vars=None):
    """methods の各方法の全ての国のスコア(大きいほど外れている)。"""
    S = {}
    if "SD" in methods or "OD" in methods:
        sd, od = loo_pca_distances(data, K)
        if "SD" in methods:
            S["PCA 主成分空間での距離"] = sd
        if "OD" in methods:
            S["PCA 直交距離"] = od
    if "KPCA" in methods:
        S["カーネルPCA 再構成誤差"] = loo_kpca_error(data, K)
    if "LOF" in methods:
        S["LOF"] = lof_scores(data, KNN)
    if "LiNGAM" in methods:
        F = (lingam_vars - lingam_vars.mean()) / lingam_vars.std()
        S["LiNGAM 外生的な誤差"] = loo_residual_scores(F, lingam_fit)
    return S


def within(k):
    return pd.read_csv(f"results/within_{k}_factors.csv", index_col=0)


if __name__ == "__main__":
    from issp_analysis import issp_indicators
    import integrated as M
    ALL = ["SD", "OD", "KPCA", "LOF", "LiNGAM"]
    jobs = []
    for name, key in [("WDI", "wdi"), ("V-Dem", "vdem"), ("FAO", "fao")]:
        jobs.append((name, M.build([name], M.COUNTRIES)[0], "JPN", ALL, within(key)))
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T
    jobs.append(("WVS第7波", prep(W), "JPN", ["KPCA", "LiNGAM"], within("wvs")))
    for name, path in [("ISSP 2021", "data/issp/ZA8000_v2-0-0.dta"), ("ISSP 2022", "data/issp/ZA10000_v2-0-0.dta")]:
        jobs.append((name, prep(issp_indicators(path)[0].T), "JP", ["SD", "OD", "KPCA", "LOF"], None))
    g = pd.read_stata("data/gps/country.dta").set_index("isocode")
    G = g[["patience", "risktaking", "posrecip", "negrecip", "altruism", "trust"]].dropna()
    jobs.append(("GPS", (G - G.mean()) / G.std(), "JPN", ["KPCA", "LOF", "LiNGAM"], G))
    out = []
    for name, Z, t, ms, L in jobs:
        print(f"{name}: 行列 {Z.shape}" + (f"、LiNGAM {L.shape}" if L is not None else ""), flush=True)
        R = run(Z, t, ms, L).assign(データ=name)
        print(R.to_string(index=False), flush=True)
        out.append(R)
    pd.concat(out).to_csv("results/fill_matrix.csv", index=False)
