"""探索的: EAで日本(岡山、Ed5)と沖縄(Ed7)を珍しくしている変数。各変数で同じ値を持つ社会の割合を、全体と国家を持つ社会の中で出す。"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import categorical_matrix

P = "data/dplace/dplace-dataset-ea-main/cldf"


def share_table(M, target, ref=None):
    """target に値のある各変数で、その値を持つ単位の割合(その変数に値のある単位のうち。ref を渡せばその単位に限る)。"""
    R = M if ref is None else M.loc[M.index.intersection(ref)]
    out = {}
    for v in M.columns[M.loc[target].notna()]:
        col = R[v].dropna()
        out[v] = (M.loc[target, v], float((col == M.loc[target, v]).mean()), len(col))
    return pd.DataFrame.from_dict(out, orient="index", columns=["値", "割合", "単位の数"])


def main():
    import cat_outlier as U
    M = U.dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1)
    C, _ = categorical_matrix(M)
    M = M[C.columns]
    dat = pd.read_csv(f"{P}/data.csv", low_memory=False)
    states = set(dat.Soc_ID[dat.Code_ID.isin(["EA033-4", "EA033-5"])])
    var = pd.read_csv(f"{P}/variables.csv").set_index("ID").Name
    code = pd.read_csv(f"{P}/codes.csv").set_index("ID").Name
    out = []
    for t, name in [("Ed5", "日本(岡山)"), ("Ed7", "沖縄")]:
        a = share_table(M, t)
        b = share_table(M, t, states)
        T = a.join(b[["割合"]].rename(columns={"割合": "国家社会での割合"}))
        T.insert(0, "変数", T.index.map(var))
        T["値の意味"] = T["値"].map(code)
        T = T.sort_values("割合")
        print(f"== {name}: 変数 {len(T)}", flush=True)
        print(T.head(15)[["変数", "値の意味", "割合", "国家社会での割合"]].round(3).to_string(), flush=True)
        out.append(T.assign(社会=name))
    pd.concat(out).to_csv("results/ea_profile.csv")


if __name__ == "__main__":
    main()
