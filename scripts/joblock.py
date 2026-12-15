"""ISSP 2015 で「移れずに会社にしがみつくことが、やる気をそぐ」仮説を確かめる(joblock_plan.md)。"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/issp/ZA6770_v2-1-0.dta"
OUT = ROOT / "results/joblock"

OECD_OTHERS = ["AU", "AT", "BE", "CL", "CZ", "DK", "EE", "FI", "FR", "DE", "HU", "IS",
               "IL", "MX", "NZ", "NO", "PL", "SK", "SI", "ES", "SE", "CH", "GB", "US"]
CELLS = ["sat_easy", "sat_hard", "dis_easy", "dis_hard"]


def _valid(s, lo, hi):
    return s.where((s >= lo) & (s <= hi))


def prepare(raw, labels):
    """raw: 数値コードのままのISSP 2015。labels: country の値 → 'JP-Japan' のようなラベル。"""
    raw = raw.copy()
    # デンマークは年齢が階級(DK_AGE、値は階級の中央)でしか公開されておらず、AGE は 0。
    dk = raw.DK_AGE.isin([22, 31, 41, 51, 61]) if "DK_AGE" in raw else pd.Series(False, index=raw.index)
    raw["AGE"] = raw.AGE.where(~dk, raw.get("DK_AGE"))
    d = raw[(raw.WORK == 1) & (raw.EMPREL == 1) & raw.AGE.between(20, 64)].copy()
    out = pd.DataFrame(index=d.index)
    out["country"] = d.country.map(labels).str[:2]
    out["w"] = d.WEIGHT
    v45 = _valid(d.v45, 1, 5)
    out["effort"] = 6 - v45
    out["effort_agree"] = (v45 <= 2).astype(float).where(v45.notna())
    out["effort_mid"] = (v45 == 3).astype(float).where(v45.notna())
    v44 = _valid(d.v44, 1, 7)
    out["sat"] = 8 - v44
    out["dissat"] = (v44 >= 5).astype(float).where(v44.notna())
    v50 = _valid(d.v50, 1, 5)
    out["v50"] = v50
    out["hard"] = (v50 >= 4).astype(float).where(v50.notna())
    out["trapped"] = (out.dissat * out.hard).where(out.dissat.notna() & out.hard.notna())
    v51 = _valid(d.v51, 1, 4)
    out["search"] = (v51 <= 2).astype(float).where(v51.notna())
    v47 = _valid(d.v47, 1, 5)
    out["stay"] = (v47 <= 2).astype(float).where(v47.notna())
    out["female"] = (d.SEX == 2).astype(float).where(d.SEX.isin([1, 2]))
    out["age"] = d.AGE.astype(float)
    out["degree"] = _valid(d.DEGREE, 0, 6)
    out["cell"] = cell_of(out.dissat, out.hard)
    return out


def cell_of(dissat, hard):
    lab = np.where(dissat == 1, "dis_", "sat_")
    lab = np.char.add(lab.astype(str), np.where(hard == 1, "hard", "easy"))
    return pd.Series(lab, index=dissat.index).where(dissat.notna() & hard.notna())


def wmean(x, w):
    m = x.notna() & w.notna()
    return float(np.average(x[m], weights=w[m])) if m.any() else np.nan


def country_table(d, cols):
    rows = {c: {k: wmean(g[k], g.w) for k in cols} | {"n": len(g)} for c, g in d.groupby("country")}
    return pd.DataFrame(rows).T


def rank_desc(s, key):
    """key の値が s の中で大きい方から何位か(同点は平均の順位)。"""
    return float(s.rank(ascending=False, method="average")[key])


def cell_shares(g, cells, col="cell"):
    m = g[col].notna()
    w = g.w[m].groupby(g[col][m]).sum()
    return (w / w.sum()).reindex(cells, fill_value=0.0)


def cell_means(g, y, cells, col="cell"):
    m = g[col].notna() & g[y].notna()
    gg = g[m]
    return pd.Series({c: wmean(gg[y][gg[col] == c], gg.w[gg[col] == c]) for c in cells})


def decompose(d, y, cells, jp="JP", others=OECD_OTHERS, col="cell"):
    """日本と比較群(国を等しく重み付け)の y の差のうち、組み合わせの構成で説明できる割合。"""
    sub = d[d[col].notna() & d[y].notna()]
    j = sub[sub.country == jp]
    p_j, m_j = cell_shares(j, cells, col), cell_means(j, y, cells, col)
    oth = [sub[sub.country == c] for c in others if (sub.country == c).any()]
    p_o = pd.concat([cell_shares(g, cells, col) for g in oth], axis=1).mean(axis=1)
    m_o = pd.concat([cell_means(g, y, cells, col) for g in oth], axis=1).mean(axis=1)
    jp_mean = wmean(j[y], j.w)
    other_mean = float(np.mean([wmean(g[y], g.w) for g in oth]))
    gap = other_mean - jp_mean
    cf1 = float((p_o * m_j).sum())
    cf2 = float((p_j * m_o).sum())
    return {"jp": jp_mean, "others": other_mean, "gap": gap,
            "cf1": cf1, "share1": (cf1 - jp_mean) / gap,
            "cf2": cf2, "share2": (other_mean - cf2) / gap}


def resample_within(d, rng):
    parts = [g.iloc[rng.integers(0, len(g), len(g))] for _, g in d.groupby("country")]
    return pd.concat(parts)


def bootstrap(d, fn, reps, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([fn(resample_within(d, rng)) for _ in range(reps)])


def design(g):
    X = pd.DataFrame({"dissat": g.dissat, "hard": g.hard, "dissat_x_hard": g.dissat * g.hard,
                      "female": g.female, "age": g.age, "age2": g.age ** 2 / 100,
                      "degree": g.degree}, index=g.index)
    return sm.add_constant(X, has_constant="add")


def fit_interaction(g, y="effort"):
    X = design(g)
    m = X.notna().all(axis=1) & g[y].notna() & g.w.notna()
    r = sm.WLS(g[y][m], X[m], weights=g.w[m]).fit(cov_type="HC1")
    lo, hi = r.conf_int().loc["dissat_x_hard"]
    return {"coef": r.params["dissat_x_hard"], "lo": lo, "hi": hi,
            "hard": r.params["hard"], "dissat": r.params["dissat"], "n": int(m.sum())}


def fit_pooled(d, countries, y="effort"):
    g = d[d.country.isin(countries)]
    X = design(g)
    fe = pd.get_dummies(g.country, drop_first=True, dtype=float)
    X = pd.concat([X, fe], axis=1)
    m = X.notna().all(axis=1) & g[y].notna() & g.w.notna()
    r = sm.WLS(g[y][m], X[m], weights=g.w[m]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g.country[m])[0]})
    lo, hi = r.conf_int().loc["dissat_x_hard"]
    return {"coef": r.params["dissat_x_hard"], "lo": lo, "hi": hi,
            "hard": r.params["hard"], "dissat": r.params["dissat"], "n": int(m.sum())}


def judge(trapped_rank, n_countries, coef_hi, coef, share1, share2):
    if trapped_rank > n_countries / 2 or (share1 < 0.1 and share2 < 0.1):
        return "不支持"
    if trapped_rank <= n_countries / 4 and coef < 0 and coef_hi < 0 and min(share1, share2) >= 1 / 3:
        return "支持"
    return "一部だけ支持"


def load():
    r = pd.io.stata.StataReader(DATA)
    raw = r.read(convert_categoricals=False)
    lbl = r.value_labels()[dict(zip(r._varlist, r._lbllist))["country"]]
    return prepare(raw, lbl)


def main(reps=1000):
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    cols = ["effort", "effort_agree", "effort_mid", "sat", "dissat", "hard", "trapped", "search", "stay"]
    tab = country_table(d, cols)
    missing = set(OECD_OTHERS + ["JP"]) - set(tab.index)
    if missing or len(tab) != 37:
        raise RuntimeError(f"集計に入らなかった国がある: {sorted(missing)}、国の数 {len(tab)}")
    tab.to_csv(OUT / "country_table.csv")
    lines = ["# ISSP 2015 被雇用者20〜64歳(重み付き)", ""]
    n = len(tab)
    for c in cols:
        lines.append(f"{c}: 日本 {tab.loc['JP', c]:.3f}、大きい方から {rank_desc(tab[c], 'JP'):.0f}/{n}位、"
                     f"中央値 {tab[c].median():.3f}、比較群平均 {tab.loc[OECD_OTHERS, c].mean():.3f}")
    fits = pd.DataFrame({c: fit_interaction(g) for c, g in d.groupby("country")}).T
    fits.to_csv(OUT / "interaction_by_country.csv")
    jpf = fits.loc["JP"]
    pooled = fit_pooled(d, OECD_OTHERS)
    lines += ["", "## B 不満×難しい(やる気)",
              f"日本: {jpf.coef:.3f} [{jpf.lo:.3f}, {jpf.hi:.3f}] n={jpf.n:.0f}、難しいの主効果 {jpf.hard:.3f}、不満 {jpf.dissat:.3f}",
              f"小さい方から {fits.coef.rank()['JP']:.0f}/{len(fits)}位、負の国 {(fits.coef < 0).sum()}、上限<0の国 {(fits.hi < 0).sum()}",
              f"比較群まとめ: {pooled['coef']:.3f} [{pooled['lo']:.3f}, {pooled['hi']:.3f}] 難しい {pooled['hard']:.3f} 不満 {pooled['dissat']:.3f}"]
    dc = decompose(d, "effort", CELLS)
    bc = bootstrap(d, lambda x: decompose(x, "effort", CELLS), reps)
    dd = d.assign(v50cell=d.v50.astype("Int64").astype(str).where(d.v50.notna()))
    v50cells = ["1", "2", "3", "4", "5"]
    ds = decompose(dd, "sat", v50cells, col="v50cell")
    bs = bootstrap(dd, lambda x: decompose(x, "sat", v50cells, col="v50cell"), reps)
    for name, r, b in [("C やる気 × 不満・難しい", dc, bc), ("D 満足度 × v50", ds, bs)]:
        q = b.quantile([0.025, 0.975])
        lines += ["", f"## {name}",
                  f"日本 {r['jp']:.3f}、比較群 {r['others']:.3f}、差 {r['gap']:.3f}",
                  f"方向1: 反実仮想 {r['cf1']:.3f}、説明割合 {r['share1']:.3f} [{q.share1.iloc[0]:.3f}, {q.share1.iloc[1]:.3f}]",
                  f"方向2: 反実仮想 {r['cf2']:.3f}、説明割合 {r['share2']:.3f} [{q.share2.iloc[0]:.3f}, {q.share2.iloc[1]:.3f}]"]
    j = d[d.country == "JP"]
    lines += ["", "## 日本の組み合わせ別(割合、やる気の平均)",
              cell_shares(j, CELLS).round(3).to_string(), cell_means(j, "effort", CELLS).round(3).to_string(),
              "比較群", pd.concat([cell_shares(d[d.country == c], CELLS) for c in OECD_OTHERS], axis=1).mean(axis=1).round(3).to_string(),
              pd.concat([cell_means(d[d.country == c], "effort", CELLS) for c in OECD_OTHERS], axis=1).mean(axis=1).round(3).to_string()]
    verdict = judge(rank_desc(tab.trapped, "JP"), n, jpf.hi, jpf.coef, dc["share1"], dc["share2"])
    lines += ["", f"## 判定: {verdict}"]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
