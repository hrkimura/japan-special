"""探索的: EAから、20世紀半ばの工業国として記録されたことに関わる3変数を除いて、日本の順位と総合点の順位を計算し直す。"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import rank_p
from core import rarity_scores

P = "data/dplace/dplace-dataset-ea-main/cldf"
DROP = ["EA033", "EA044", "EA055"]
TARGET = "Ed5"


def filter_long(dat, vt, target, min_soc_frac, min_var_n, drop_cont, drop=()):
    """ethno_grambank.py / cat_outlier.py の dplace と同じ絞り込みを、drop の変数を除いてから行う。"""
    dat = dat[~dat.Code_ID.fillna("").str.endswith("-NA")]
    dat = dat[~dat.Var_ID.isin(drop)]
    if drop_cont:
        dat = dat[dat.Var_ID.map(vt) != "Continuous"]
    dat = dat.drop_duplicates(["Soc_ID", "Var_ID"]).copy()
    dat["value"] = dat.Code_ID.fillna(dat.Value.astype(str))
    nvar = dat.groupby("Var_ID").Soc_ID.nunique()
    keep = set(dat.Var_ID[dat.Soc_ID == target]) & set(nvar.index[nvar >= min_var_n])
    dat = dat[dat.Var_ID.isin(keep)]
    cov = dat.groupby("Soc_ID").size()
    return dat[dat.Soc_ID.isin(cov.index[cov >= min_soc_frac * len(keep)])]


def scores(drop):
    import cat_outlier as U
    dat = pd.read_csv(f"{P}/data.csv", low_memory=False)
    vt = pd.read_csv(f"{P}/variables.csv").set_index("ID").type
    region = pd.read_csv(f"{P}/societies.csv").set_index("ID").region
    L = filter_long(dat, vt, TARGET, 0.7, 1, False, drop)
    V = pd.DataFrame({"unit": L.Soc_ID, "var": L.Var_ID, "value": L.value, "group": region.reindex(L.Soc_ID).values})
    rare = rarity_scores(V)[0]["score"]
    M = filter_long(dat, vt, TARGET, 0.7, 1, True, drop).pivot(index="Soc_ID", columns="Var_ID", values="value")
    S, _ = U.scores(M)
    S["値の珍しさ"] = rare
    return S, M.shape


def main():
    import cat_outlier as U
    from ranking import composite
    dat = pd.read_csv(f"{P}/data.csv", low_memory=False)
    vt = pd.read_csv(f"{P}/variables.csv").set_index("ID").type
    base = filter_long(dat, vt, TARGET, 0.7, 1, True).pivot(index="Soc_ID", columns="Var_ID", values="value")
    ref = U.dplace("dplace-dataset-ea-main", TARGET, 0.7, 1)
    assert base.shape == ref.shape and base.fillna("").equals(ref.loc[base.index, base.columns].fillna(""))
    region = pd.read_csv(f"{P}/societies.csv").set_index("ID").region
    L = filter_long(dat, vt, TARGET, 0.7, 1, False)
    V = pd.DataFrame({"unit": L.Soc_ID, "var": L.Var_ID, "value": L.value, "group": region.reindex(L.Soc_ID).values})
    old = pd.read_csv("results/ea_scores.csv", index_col=0)["score"]
    new = rarity_scores(V)[0]["score"]
    print("3変数を除かないときの値の珍しさの再現(最大の差):", float(np.abs(new - old.reindex(new.index)).max()), flush=True)
    S, shape = scores(DROP)
    print(f"3変数({', '.join(DROP)})を除いた: 社会 {shape[0]}、変数 {shape[1]}", flush=True)
    for m, s in S.items():
        r, p = rank_p(s.dropna(), TARGET)
        print(f"  {m}: 日本 {r}/{len(s.dropna())} (p={p:.3f})", flush=True)
    R = composite(S)
    r = int(R.index.get_loc(TARGET)) + 1
    print(f"総合点: 日本 {r}/{len(R)}(総合点 {R.loc[TARGET, '総合点']:.3f})", flush=True)
    print("総合点の上位10:", ", ".join(R.index[:10]), flush=True)
    R.to_csv("results/ea_drop_ranking.csv")


if __name__ == "__main__":
    main()
