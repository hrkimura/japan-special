"""日本で仕事に不満な人が多い原因の切り分け(joblock_plan.md §10)。"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scripts.joblock import DATA, OECD_OTHERS, OUT, prepare, resample_within

LIKERT5 = {"v22": "安定", "v23": "収入", "v24": "昇進", "v25": "面白い", "v26": "独立", "v27": "人の役に立つ",
           "v28": "社会の役に立つ", "v29": "人との接触", "v30": "重い肉体労働", "v31": "ストレス",
           "v32": "勤務中の在宅", "v33": "週末勤務", "v38": "仕事→家庭", "v39": "家庭→仕事",
           "v42": "経営との関係", "v43": "同僚との関係"}
IMPORTANCE = [f"v{i}" for i in range(3, 12)]
STYLE_ITEMS = ["v1", "v2"] + IMPORTANCE + ["v17", "v18", "v95", "v96"]
BLOCKS = {
    "報酬": ["v22", "v23", "v24"],
    "中身": ["v25", "v26", "v27", "v28", "v29", "v40", "v41"],
    "裁量": ["v34", "v36", "sched_change", "sched_short"],
    "負担": ["v30", "v31", "v32", "v33", "v37", "v38", "v39", "hours", "harass"],
    "人間関係": ["v42", "v43"],
    "属性": ["female", "age", "age2", "degree", "sup", "public"],
}
FACTUAL = ["hours", "v30", "v32", "v33", "v34", "sched_change", "sched_short", "v36", "v41", "harass", "sup",
           "public", "female", "age", "age2", "degree"]


def _v(s, lo, hi):
    return s.where((s >= lo) & (s <= hi)).astype(float)


def _yes(s):
    return (s == 1).astype(float).where(s.isin([1, 2]))


def job_vars(raw):
    o = pd.DataFrame(index=raw.index)
    for c in list(LIKERT5) + IMPORTANCE:
        o[c] = _v(raw[c], 1, 5)
    o["v40"] = _v(raw.v40, 1, 4)
    o["v41"] = _yes(raw.v41)
    o["v34"] = _v(raw.v34, 1, 3)
    o["v36"] = _v(raw.v36, 1, 3)
    o["v37"] = _v(raw.v37, 1, 4)
    v35 = _v(raw.v35, 1, 3)
    o["sched_change"] = (v35 == 2).astype(float).where(v35.notna())
    o["sched_short"] = (v35 == 3).astype(float).where(v35.notna())
    o["hours"] = _v(raw.WRKHRS, 1, 96)
    o["harass"] = _yes(raw.V16)
    o["sup"] = _yes(raw.WRKSUP)
    o["public"] = (raw.TYPORG2 == 1).astype(float).where(raw.TYPORG2.isin([1, 2]))
    st = pd.concat([_v(raw[c], 1, 5) for c in STYLE_ITEMS], axis=1)
    k = st.notna().sum(axis=1)
    o["ers"] = (st.isin([1, 5]).sum(axis=1) / k).where(k >= 5)
    o["mrs"] = ((st == 3).sum(axis=1) / k).where(k >= 5)
    return o


def build(raw, labels):
    d = prepare(raw, labels)
    d = d.join(job_vars(raw).loc[d.index])
    d["age2"] = d.age ** 2 / 100
    return d


def country_weights(g):
    """国ごとに重みの合計を1にそろえる。"""
    return g.w / g.groupby("country").w.transform("sum")


def _wls(y, X, w):
    return sm.WLS(y, sm.add_constant(X, has_constant="add"), weights=w).fit().params


def oaxaca(d, y, xcols, blocks, jp="JP", others=OECD_OTHERS):
    """比較群 − 日本 の y の差を、xcols の平均の差で説明する(参照1: 比較群の傾き、参照2: 日本の傾き)。"""
    sub = d[d[[y] + xcols].notna().all(axis=1) & d.w.notna()]
    o = sub[sub.country.isin(others)]
    j = sub[sub.country == jp]
    wo, wj = country_weights(o), j.w / j.w.sum()
    fe = pd.get_dummies(o.country, drop_first=True, dtype=float)
    b_o = _wls(o[y], pd.concat([o[xcols], fe], axis=1), wo)[xcols]
    b_j = _wls(j[y], j[xcols], wj)[xcols]
    mo = (o[xcols].mul(wo, axis=0).sum() / wo.sum())
    mj = (j[xcols].mul(wj, axis=0).sum())
    diff = mo - mj
    gap = float((o[y] * wo).sum() / wo.sum() - (j[y] * wj).sum())
    out = {"gap": gap, "n_jp": len(j), "n_oth": len(o)}
    for ref, b in [("1", b_o), ("2", b_j)]:
        contrib = diff * b
        out[f"share{ref}"] = float(contrib.sum() / gap)
        for name, cols in blocks.items():
            out[f"{name}{ref}"] = float(contrib[cols].sum() / gap)
    return out


def std_diff(d, cols, jp="JP", others=OECD_OTHERS):
    """(日本の平均 − 比較群の平均) ÷ 比較群の個人の標準偏差。比較群は国を等しく重み付け。"""
    o = d[d.country.isin(others)]
    j = d[d.country == jp]
    rows = {}
    for c in cols:
        oo, jj = o[o[c].notna()], j[j[c].notna()]
        wo = country_weights(oo)
        mo = (oo[c] * wo).sum() / wo.sum()
        sd = np.sqrt((wo * (oo[c] - mo) ** 2).sum() / wo.sum())
        mj = np.average(jj[c], weights=jj.w)
        rows[c] = {"jp": mj, "others": mo, "std_diff": (mj - mo) / sd}
    return pd.DataFrame(rows).T


def boot_oaxaca(d, y, xcols, blocks, reps, seed=0):
    rng = np.random.default_rng(seed)
    keep = d[d.country.isin(OECD_OTHERS + ["JP"])]
    return pd.DataFrame([oaxaca(resample_within(keep, rng), y, xcols, blocks) for _ in range(reps)])


def main(reps=300):
    from scripts.joblock import country_table, rank_desc
    r = pd.io.stata.StataReader(DATA)
    raw = r.read(convert_categoricals=False)
    lbl = r.value_labels()[dict(zip(r._varlist, r._lbllist))["country"]]
    d = build(raw, lbl)
    a_cols = sum(BLOCKS.values(), [])
    models = {
        "A": (a_cols, BLOCKS),
        "B": (a_cols + IMPORTANCE, BLOCKS | {"期待": IMPORTANCE}),
        "C2": (FACTUAL, {"客観的な項目": FACTUAL}),
        "C3": (a_cols + ["ers", "mrs"], BLOCKS | {"答え方": ["ers", "mrs"]}),
        "D2": (a_cols + ["v50"], BLOCKS | {"移りにくさ": ["v50"]}),
    }
    lines = ["# 日本で不満な人が多い原因の切り分け(§10)", ""]
    rows = []
    for name, (cols, blocks) in models.items():
        est = oaxaca(d, "dissat", cols, blocks)
        q = boot_oaxaca(d, "dissat", cols, blocks, reps).quantile([0.025, 0.975])
        rows.append(pd.DataFrame({"est": est, "lo": q.loc[0.025], "hi": q.loc[0.975]}).assign(model=name))
        lines.append(f"## モデル{name}(日本 n={est['n_jp']}、比較群 n={est['n_oth']}、差 {est['gap']:.3f})")
        for k in ["share"] + list(blocks):
            lines.append(f"  {k}: 参照1 {est[k + '1']:.3f} [{q.loc[0.025, k + '1']:.3f}, {q.loc[0.975, k + '1']:.3f}]、"
                         f"参照2 {est[k + '2']:.3f} [{q.loc[0.025, k + '2']:.3f}, {q.loc[0.975, k + '2']:.3f}]")
    pd.concat(rows).to_csv(OUT / "cause_oaxaca.csv")
    sd = std_diff(d, a_cols + IMPORTANCE + ["ers", "mrs"])
    sd.to_csv(OUT / "cause_std_diff.csv")
    lines += ["", "## 日本と比較群の差(比較群の標準偏差の単位)", sd.round(3).to_string()]
    t = country_table(d, ["ers", "mrs"])
    lines += ["", f"ERS: 日本 {t.loc['JP', 'ers']:.3f}、低い方から {len(t) + 1 - rank_desc(t.ers, 'JP'):.0f}/{len(t)}位",
              f"MRS: 日本 {t.loc['JP', 'mrs']:.3f}、高い方から {rank_desc(t.mrs, 'JP'):.0f}/{len(t)}位"]
    (OUT / "cause.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
