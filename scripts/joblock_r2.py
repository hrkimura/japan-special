"""客観的な項目と本人の評価で、仕事の満足度をどこまで説明できるかの国による違い(joblock_plan.md §23)。"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scripts.joblock import OUT
from scripts.joblock_cause import BLOCKS, FACTUAL

ATTR = BLOCKS["属性"]
OBJ = list(dict.fromkeys(FACTUAL + ATTR))
SUBJ = [c for c in sum(BLOCKS.values(), []) if c not in OBJ] + ATTR
MIN_N = 200


def adj_r2(y, X, w):
    """重み付き最小二乗の自由度調整済み R²。その国で値が一つしかない変数は除く。"""
    X = X.loc[:, X.nunique() > 1]
    return float(sm.WLS(y, sm.add_constant(X, has_constant="add"), weights=w).fit().rsquared_adj)


def r2_set(g, y="sat", obj=OBJ, subj=SUBJ):
    allc = list(dict.fromkeys(obj + subj))
    r_o, r_s, r_a = (adj_r2(g[y], g[c], g.w) for c in (obj, subj, allc))
    return {"n": len(g), "r2_obj": r_o, "r2_subj": r_s, "r2_all": r_a, "d_subj": r_a - r_o, "d_obj": r_a - r_s}


def complete(d, y="sat", obj=OBJ, subj=SUBJ):
    cols = [y, "w"] + list(dict.fromkeys(obj + subj))
    return d[d[cols].notna().all(axis=1)]


def country_r2(d, y="sat", obj=OBJ, subj=SUBJ, min_n=MIN_N):
    c = complete(d, y, obj, subj)
    rows = {k: r2_set(g, y, obj, subj) for k, g in c.groupby("country") if len(g) >= min_n}
    return pd.DataFrame(rows).T


def percentile(s, key):
    """key の値が、全体の中で下から何割の位置か(0 = 最下位、1 = 最上位)。"""
    return float((s < s[key]).sum() / (len(s) - 1))


def judge(pct):
    """§23 の判定。pct: 日本の百分位(r2_obj, d_obj, d_subj)。"""
    if pct["d_subj"] >= 0.75 and (pct["r2_obj"] <= 0.25 or pct["d_obj"] <= 0.25):
        return "日本は本人の評価の比重が大きい"
    if all(0.25 <= pct[k] <= 0.75 for k in ("d_subj", "r2_obj")):
        return "日本と他国で違わない"
    return "一部だけ"


def boot_jp(d, reps, seed=0, y="sat", jp="JP"):
    rng = np.random.default_rng(seed)
    j = complete(d[d.country == jp], y)
    return pd.DataFrame([r2_set(j.iloc[rng.integers(0, len(j), len(j))], y) for _ in range(reps)])


def main(reps=300):
    from scripts.joblock import DATA
    from scripts.joblock_cause import build
    r = pd.io.stata.StataReader(DATA)
    raw = r.read(convert_categoricals=False)
    lbl = r.value_labels()[dict(zip(r._varlist, r._lbllist))["country"]]
    d = build(raw, lbl)
    t = country_r2(d)
    keys = ["r2_obj", "r2_subj", "r2_all", "d_subj", "d_obj"]
    pct = {k: percentile(t[k], "JP") for k in keys}
    q = boot_jp(d, reps)[keys].quantile([0.025, 0.975])
    lines = ["# 客観的な項目と本人の評価の説明力(§23)", "",
             f"対象国 {len(t)}(欠測なし {MIN_N}人以上)。O = {OBJ}", f"S = {SUBJ}", ""]
    for k in keys:
        lines.append(f"{k}: 日本 {t.loc['JP', k]:.3f} [{q.loc[0.025, k]:.3f}, {q.loc[0.975, k]:.3f}]、"
                     f"他国の中央値 {t.drop('JP')[k].median():.3f}、日本の百分位 {pct[k]:.2f}")
    lines += ["", f"判定: {judge(pct)}", "", t.sort_values("d_subj").round(3).to_string()]
    t.to_csv(OUT / "r2_by_country.csv")
    (OUT / "r2.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
