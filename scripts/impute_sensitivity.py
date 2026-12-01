"""分析V: 欠損の補い方(中央値・最頻値 / kNNによる借用 / 欠損のある変数を除く)で、図1の②③④の日本の順位が変わるかを見る。"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import complete_columns, knn_hotdeck

OUT = "results/impute_sensitivity.csv"
SEEDS = range(10)
KNN_DONORS = 5
MIN_VARS = 10


def fills(categorical):
    """補い方の名前と関数(None は元の方法)。"""
    out = [("元の方法", None)]
    out += [(f"kNN借用{s}", lambda X, s=s: knn_hotdeck(X, KNN_DONORS, np.random.default_rng(s), categorical))
            for s in SEEDS]
    out.append(("欠損のある変数を除く", complete_columns))
    return out


def guarded(fill):
    """変数の除外で残る変数が MIN_VARS 未満なら止める。"""
    if fill is not complete_columns:
        return fill

    def f(X):
        Y = complete_columns(X)
        if Y.shape[1] < MIN_VARS:
            raise ValueError(f"残る変数が{Y.shape[1]}")
        return Y
    return f


def summarize(R):
    """各マスについて、元の方法・kNN借用の順位の中央値(と範囲)・変数を除いた版の p と、p<0.05 が分かれたかどうか。"""
    rows = []
    for (d, m), g in R.groupby(["データ", "方法"], sort=False):
        n = g["単位の数"].iloc[0]
        base = g[g["補い方"] == "元の方法"]["順位"]
        knn = g[g["補い方"].str.startswith("kNN借用")]["順位"]
        comp = g[g["補い方"] == "欠損のある変数を除く"]["順位"]
        r0 = base.iloc[0]
        rk = float(np.median(knn))
        rc = comp.iloc[0] if len(comp) and comp.notna().iloc[0] else np.nan
        ps = [r / n for r in (r0, rk, rc) if not np.isnan(r)]
        rows.append({"データ": d, "方法": m, "単位の数": n, "元の順位": r0,
                     "kNN順位の中央値": rk, "kNN最小": knn.min(), "kNN最大": knn.max(), "変数を除いた順位": rc,
                     "p<0.05が分かれる": len({p < 0.05 for p in ps}) > 1})
    return pd.DataFrame(rows)


def jobs():
    """(データ名, 単位の数え方, 補い方を受けて結果の表を返す関数, カテゴリか) の一覧。"""
    import cat_outlier as U
    import fill_matrix as T
    import integrated as M
    from issp_analysis import issp_indicators
    num = ["SD", "OD", "KPCA", "LOF"]
    out = []
    for name in ["WDI", "V-Dem", "FAO"]:
        out.append((name, lambda f, name=name: T.run(M.build([name], M.COUNTRIES, fill=f)[0], "JPN", num), False))
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T
    out.append(("WVS第7波", lambda f: T.run(T.prep(W, f), "JPN", num), False))
    for name, path in [("ISSP 2021", "data/issp/ZA8000_v2-0-0.dta"), ("ISSP 2022", "data/issp/ZA10000_v2-0-0.dta")]:
        I = issp_indicators(path)[0].T
        out.append((name, lambda f, I=I: T.run(T.prep(I, f), "JP", num), False))
    out.append(("統合A", lambda f: T.run(M.build(M.TIERS["A"], M.COUNTRIES, fill=f)[0], "JPN", num), False))
    out.append(("統合B", lambda f: T.run(M.build(M.TIERS["B"], M.WVS_C, fill=f)[0], "JPN", num), False))
    cats = [("WALS", U.wals, "jpn"), ("Grambank", U.grambank, "nucl1643"),
            ("Ethnographic Atlas", lambda: U.dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1), "Ed5"),
            ("SCCS", lambda: U.dplace("dplace-dataset-sccs-main", "SCCS117", 0.5, 100), "SCCS117")]
    for name, load, t in cats:
        Mx = load()
        out.append((name, lambda f, Mx=Mx, t=t: U.run(Mx, t, f)[0], True))
    return out


def main():
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["データ", "補い方"])
    seen = set(zip(done["データ"], done["補い方"]))
    for name, run, cat in jobs():
        for label, fill in fills(cat):
            if (name, label) in seen:
                continue
            try:
                R = run(guarded(fill)).rename(columns={"国の数": "単位の数"})
            except ValueError as e:
                print(f"{name} {label}: 計算できない({e})", flush=True)
                R = pd.DataFrame({"方法": [None], "順位": [np.nan], "単位の数": [np.nan], "p": [np.nan]})
            R = R.assign(データ=name, 補い方=label)
            print(f"{name} {label}: " + ", ".join(f"{m} {r}/{n}" for m, r, n in zip(R["方法"], R["順位"], R["単位の数"])),
                  flush=True)
            R.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    R = pd.read_csv(OUT).dropna(subset=["方法"])
    S = summarize(R)
    S.to_csv("results/impute_sensitivity_summary.csv", index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
