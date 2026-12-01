"""分析U: 文法・民族誌のデータでの②③④。"""
import sys

import pandas as pd

sys.path.insert(0, "scripts")
from analysis_utils import (categorical_matrix, lof_scores, loo_kpca_error, loo_pca_distances, mean_mismatch,
                            plain_rarity, rank_p)

K, KNN = 5, 5


def wals():
    d = "data/wals/wals-master/cldf"
    L = pd.read_csv(f"{d}/languages.csv")
    L = L[L.Genus.notna() & ~L.ID.str.startswith(("family-", "genus-"))]
    V = pd.read_csv(f"{d}/values.csv")
    V = V[V.Language_ID.isin(L.ID)]
    n = V.groupby("Language_ID").size()
    V = V[V.Language_ID.isin(n.index[n >= 60])]
    return V.pivot_table(index="Language_ID", columns="Parameter_ID", values="Value", aggfunc="first")


def grambank():
    g = "data/grambank/grambank-1.0.3/cldf"
    v = pd.read_csv(f"{g}/values.csv")
    v = v[v.Value != "?"]
    n = v.groupby("Language_ID").size()
    v = v[v.Language_ID.isin(n.index[n >= 150])]
    return v.pivot_table(index="Language_ID", columns="Parameter_ID", values="Value", aggfunc="first")


def dplace(name, target, min_soc_frac, min_var_n):
    """ethno_grambank.py の dplace(drop_cont=True) と同じ絞り込み。"""
    p = f"data/dplace/{name}/cldf"
    dat = pd.read_csv(f"{p}/data.csv", low_memory=False)
    vt = pd.read_csv(f"{p}/variables.csv").set_index("ID").type
    dat = dat[~dat.Code_ID.fillna("").str.endswith("-NA")]
    dat = dat[dat.Var_ID.map(vt) != "Continuous"]
    dat = dat.drop_duplicates(["Soc_ID", "Var_ID"])
    dat["value"] = dat.Code_ID.fillna(dat.Value.astype(str))
    nvar = dat.groupby("Var_ID").Soc_ID.nunique()
    keep = set(dat.Var_ID[dat.Soc_ID == target]) & set(nvar.index[nvar >= min_var_n])
    dat = dat[dat.Var_ID.isin(keep)]
    cov = dat.groupby("Soc_ID").size()
    dat = dat[dat.Soc_ID.isin(cov.index[cov >= min_soc_frac * len(keep)])]
    return dat.pivot(index="Soc_ID", columns="Var_ID", values="value")


def run(M, target, fill=None):
    S, C = scores(M, fill)
    rows = []
    for m, s in S.items():
        r, p = rank_p(s, target)
        rows.append((m, r, len(s), p))
    return pd.DataFrame(rows, columns=["方法", "順位", "単位の数", "p"]), C, S["平均の不一致率"]


def scores(M, fill=None):
    """全ての単位の各方法のスコア(大きいほど外れている)と、補った値の表。"""
    C, X = categorical_matrix(M, fill=fill)
    S = {"平均の不一致率": mean_mismatch(C)}
    sd, od = loo_pca_distances(X, K)
    S["PCA 主成分空間での距離"] = sd
    S["PCA 直交距離"] = od
    S["カーネルPCA 再構成誤差"] = loo_kpca_error(X, K)
    S["LOF"] = lof_scores(X, KNN)
    return S, C


if __name__ == "__main__":
    jobs = [("WALS", wals, "jpn", "results/wals_scores.csv"),
            ("Grambank", grambank, "nucl1643", "results/grambank_scores.csv"),
            ("Ethnographic Atlas", lambda: dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1), "Ed5", "results/ea_scores.csv"),
            ("SCCS", lambda: dplace("dplace-dataset-sccs-main", "SCCS117", 0.5, 100), "SCCS117", None)]
    out, cor = [], []
    for name, load, t, wfile in jobs:
        M = load()
        R, C, mm = run(M, t)
        print(f"{name}: 単位 {C.shape[0]}、変数 {C.shape[1]}(日本の補った値 {int(M.loc[t, C.columns].isna().sum())})", flush=True)
        print(R.to_string(index=False), flush=True)
        out.append(R.assign(データ=name))
        c = {"データ": name, "重み付けなしの珍しさ": mm.rank().corr(plain_rarity(C).rank())}
        if wfile:
            w = pd.read_csv(wfile, index_col=0)["score"]
            c["元の値の珍しさ"] = mm.rank().corr(w.reindex(mm.index).rank())
        cor.append(c)
        print("  平均の不一致率と値の珍しさの順位相関:", {k: round(v, 3) for k, v in c.items() if k != "データ"}, flush=True)
    pd.concat(out).to_csv("results/cat_outlier.csv", index=False)
    pd.DataFrame(cor).to_csv("results/cat_outlier_corr.csv", index=False)
