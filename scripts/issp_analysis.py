import re

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import country_level_test, gst_matrix

pd.set_option("display.width", 200)


def issp_indicators(path):
    """国ごとの指標(5種類以下の値は選択肢の割合、6種類以上は平均)。返り値: 指標×国(国名は c_alphan)、選択肢の分布、国内SD、変数ラベル、国名の対応。"""
    d = pd.read_stata(path, convert_categoricals=False)
    labels = pd.io.stata.StataReader(path).variable_labels()
    w = d.WEIGHT_COM.fillna(1.0) if "WEIGHT_COM" in d else pd.Series(1.0, index=d.index)
    C = d.country.astype(int).astype(str)
    jp = str(int(d.country[d.c_alphan == "JP"].iloc[0]))
    items = [c for c in d.columns if re.fullmatch(r"v\d+[a-z]?", c)]
    ind, tabs, sds = {}, {}, {}
    for q in items:
        x = pd.to_numeric(d[q], errors="coerce")
        ok = x.notna() & (x >= 0)
        if ok.sum() == 0:
            continue
        sub = pd.DataFrame({"c": C[ok], "x": x[ok], "w": w[ok]})
        tab = sub.groupby(["c", "x"]).w.sum().unstack(fill_value=0)
        tab = tab.div(tab.sum(axis=1), axis=0)
        tabs[q] = tab
        if tab.shape[1] <= 5:
            for v in tab.columns:
                ind[f"{q}={int(v)}"] = tab[v]
        else:
            m = (sub.w * sub.x).groupby(sub.c).sum() / sub.w.groupby(sub.c).sum()
            ind[q] = m
            mu = sub.c.map(m)
            sds[q] = np.sqrt((sub.w * (sub.x - mu) ** 2).groupby(sub.c).sum() / sub.w.groupby(sub.c).sum())
    names = dict(zip(d.country.astype(int).astype(str), d.c_alphan))
    return pd.DataFrame(ind).T.rename(columns=names), tabs, sds, labels, names


def module(path, label):
    W, tabs, sds, labels, names = issp_indicators(path)
    used, out = country_level_test(W, "JP", tail_frac=0.10, min_n=20, keep_frac=0.5)
    print(f"== {label}: 質問={len(tabs)}, 指標={len(used)}, 国={used.shape[1]}")
    res = {}
    for k in ["record", "tail"]:
        r, n, p, s = out[k]
        res[k] = p
        print(f"  K{'1' if k == 'record' else '2'} {k}: 日本の順位={r}/{n}, p={p:.3f}, 日本={s['JP']:.3f}, 上位5: "
              + ", ".join(f"{c}:{v:.3f}" for c, v in s.head(5).items()))
    G = sum(gst_matrix(t.fillna(0)).rename(index=names, columns=names) for t in tabs.values()
            if t.index.size == len(names)) / len(tabs)
    gd = G.mask(np.eye(len(G), dtype=bool)).mean(axis=1).sort_values(ascending=False)
    from analysis_utils import save_unit_scores
    save_unit_scores(label[:9], "1位・最下位の割合", out["record"][3])
    save_unit_scores(label[:9], "上下の数%に入る割合", out["tail"][3])
    save_unit_scores(label[:9], "平均の隔たり", gd)
    print(f"  K3 平均G_ST: 日本の順位={list(gd.index).index('JP') + 1}/{len(gd)}, 上位5: {', '.join(gd.index[:5])}")
    S = pd.DataFrame(sds).T.rename(columns=names)
    sr = S.rank(axis=1, pct=True).mean().sort_values()
    print(f"  K4 国内SDの平均順位(小さいほど同質): 日本の順位={list(sr.index).index('JP') + 1}/{len(sr)}, 最も同質な5: {', '.join(sr.index[:5])}")
    rows = []
    for i, s in used.iterrows():
        s = s.dropna()
        rows.append((i, labels.get(i.split("=")[0], ""), len(s), int(s.rank(ascending=False, method="max")["JP"]),
                     int(s.rank(method="max")["JP"]), s["JP"]))
    t = pd.DataFrame(rows, columns=["ind", "label", "N", "rank_top", "rank_bottom", "JP"])
    t["module"] = label
    print("  日本が単独1位/最下位の指標:")
    for _, x in t[(t.rank_top == 1) | (t.rank_bottom == 1)].iterrows():
        print(f"    {x.ind} {x.label[:70]}  {'1位' if x.rank_top == 1 else '最下位'}  JP={x.JP:.3f}")
    return res, t


if __name__ == "__main__":
    r1, t1 = module("data/issp/ZA8000_v2-0-0.dta", "ISSP 2021 健康と医療")
    r2, t2 = module("data/issp/ZA10000_v2-0-0.dta", "ISSP 2022 家族と性役割")
    print("K1 Holm:", multipletests([r1["record"], r2["record"]], method="holm")[1].round(3))
    pd.concat([t1, t2]).to_csv("results/issp_japan_indicators.csv", index=False)
