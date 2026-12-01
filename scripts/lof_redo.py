"""LOFの実装の訂正(k番目と同じ距離の単位を全て近傍に含める)に合わせ、impute_sensitivity.csv のLOFの行だけを
計算し直す。補い方とデータの作り方は impute_sensitivity.py と同じで、LOF以外の重い計算は0を返す関数に差し替える。"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import impute_sensitivity as V

KEY = ["データ", "補い方", "方法"]


def zeros(X, *args, **kwargs):
    return pd.Series(0.0, index=X.index)


def replace_lof(old, new):
    """old のLOFの行の順位・pを new の値で置き換えた表と、値が変わった行の一覧。"""
    m = old.merge(new[KEY + ["順位", "p"]], on=KEY, how="left", suffixes=("", "_新"))
    hit = m["順位_新"].notna()
    changed = m[hit & (m["順位"] != m["順位_新"])][KEY + ["単位の数", "順位", "順位_新"]]
    m.loc[hit, "順位"] = m.loc[hit, "順位_新"]
    m.loc[hit, "p"] = m.loc[hit, "p_新"]
    return m[old.columns], changed


def main():
    import cat_outlier as U
    import fill_matrix as T
    T.loo_pca_distances = lambda X, K: (zeros(X), zeros(X))
    T.loo_kpca_error = zeros
    U.loo_pca_distances = T.loo_pca_distances
    U.loo_kpca_error = zeros
    U.mean_mismatch = zeros
    rows = []
    for name, run, cat in V.jobs():
        for label, fill in V.fills(cat):
            try:
                R = run(V.guarded(fill)).rename(columns={"国の数": "単位の数"})
            except ValueError:
                continue
            rows.append(R[R["方法"] == "LOF"].assign(データ=name, 補い方=label))
            print(name, label, rows[-1]["順位"].iloc[0], flush=True)
    new = pd.concat(rows)
    old = pd.read_csv(V.OUT)
    out, changed = replace_lof(old, new)
    print(changed.to_string(index=False) if len(changed) else "変わった行なし", flush=True)
    out.to_csv(V.OUT, index=False)
    S = V.summarize(out.dropna(subset=["方法"]))
    S.to_csv("results/impute_sensitivity_summary.csv", index=False)
    print(S[S["方法"] == "LOF"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
