"""分析AC: 日本のPCA直交距離の2乗を指標ごとに分け、どの指標が日本を外れさせているかを示す(探索的)。"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import od_contrib

K, TOP = 5, 15


def main():
    import fill_matrix as T
    import integrated as M
    from issp_analysis import issp_indicators
    cb = json.load(open("results/wvs_codebook.json"))

    def wvs_label(ind):
        q, v = ind.split("=")
        e = cb.get(q, {})
        return f"{e.get('label', q)}: {e.get('cats', {}).get(v, v)}" if isinstance(e, dict) else ind
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T
    sets = [("WVS第7波", T.prep(W), "JPN", wvs_label)]
    for name, path in [("ISSP 2021", "data/issp/ZA8000_v2-0-0.dta"), ("ISSP 2022", "data/issp/ZA10000_v2-0-0.dta")]:
        X, _, _, labels, _ = issp_indicators(path)
        sets.append((name, T.prep(X.T), "JP", lambda ind, lb=labels: f"{lb.get(ind.split('=')[0], ind)} {ind}"))
    sets.append(("統合A", M.build(M.TIERS["A"], M.COUNTRIES)[0], "JPN", lambda ind: ind))
    out = []
    for name, Z, t, lab in sets:
        c = od_contrib(Z, t, K)
        share = (c / c.sum()).sort_values(ascending=False)
        print(f"== {name}: 指標 {len(c)}。上位{TOP}の指標で全体の {share.head(TOP).sum():.0%}", flush=True)
        for ind, v in share.head(TOP).items():
            sign = "高い" if Z.loc[t, ind] > Z.drop(index=t)[ind].mean() else "低い"
            print(f"  {v:5.1%}  {lab(ind)[:90]}(日本が{sign})", flush=True)
            out.append({"データ": name, "指標": ind, "説明": lab(ind), "割合": v, "日本の向き": sign})
    pd.DataFrame(out).to_csv("results/od_contrib.csv", index=False)


if __name__ == "__main__":
    main()
