"""金融危機の後の経路との比較(stagnation_plan.md §17)。"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scripts.stagnation_scm import OUT, ROOT

H = 10
FIRST = 1950


def load_jst():
    d = pd.read_stata(ROOT / "data/jst/JSTdatasetR6.dta", columns=["iso", "year", "rgdpbarro", "crisisJST"])
    d = d.assign(year=d.year.astype(int), lny=np.log(d.rgdpbarro))
    return d


def episodes(d, first=FIRST):
    e = d[(d.crisisJST == 1) & (d.year >= first)][["iso", "year"]]
    return [tuple(x) for x in e.itertuples(index=False)]


def episode_metrics(lny, iso, t, h=H):
    """lny: (iso, year) を索引とする ln y。危機の年 t から h 年間の累積と、前 h 年の趨勢を引いた値。"""
    base = lny[(iso, t - 1)]
    g = lny[(iso, t + h - 1)] - base
    pre = (base - lny[(iso, t - 1 - h)]) / h
    return {"iso": iso, "year": t, "g": g, "pre_trend": pre, "loss": g - h * pre}


def rank_worst(metrics, treated, col):
    """treated の値が、treated 以外の事例を合わせた中で悪い方(小さい方)から何番目か。同点は不利な側に数える。"""
    v = metrics.loc[treated, col]
    others = metrics.drop(index=treated)[col]
    return int((others <= v).sum()) + 1, len(others) + 1


def local_projection(d, exclude=("JPN",), h_max=H, first=FIRST):
    """ln y(t+h) - ln y(t-1) を危機のダミーに回帰(国の固定効果、ラグの成長率2期)。h ごとの係数と国でクラスターしたSE。"""
    d = d[~d.iso.isin(exclude)].sort_values(["iso", "year"]).copy()
    gr = d.groupby("iso").lny
    d["dl1"] = gr.shift(1) - gr.shift(2)
    d["dl2"] = gr.shift(2) - gr.shift(3)
    out = []
    for h in range(h_max + 1):
        y = gr.shift(-h) - gr.shift(1)
        df = d.assign(y=y)
        df = df[(df.year >= first)].dropna(subset=["y", "dl1", "dl2", "crisisJST"])
        X = pd.get_dummies(df.iso, prefix="c", drop_first=True, dtype=float)
        X = sm.add_constant(X.join(df[["crisisJST", "dl1", "dl2"]].astype(float)))
        m = sm.OLS(df.y.astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": df.iso.astype("category").cat.codes})
        out.append({"h": h, "beta": m.params["crisisJST"], "se": m.bse["crisisJST"], "n": int(m.nobs)})
    return pd.DataFrame(out)


def main():
    d = load_jst()
    lny = d.set_index(["iso", "year"]).lny
    eps = episodes(d)
    jp_alt = ("JPN", 1992)
    rows = [episode_metrics(lny, i, t) for i, t in eps + [jp_alt] if (i, t + H - 1) in lny.index]
    m = pd.DataFrame(rows).set_index(["iso", "year"])
    m.to_csv(OUT / "crisis_episodes.csv")
    print(m.sort_values("loss").round(3).to_string())
    for jp in (("JPN", 1997), jp_alt):
        others_alt = [x for x in m.index if x[0] == "JPN" and x != jp]
        mm = m.drop(index=others_alt)
        no_gfc = mm[~mm.index.get_level_values("year").isin([2007, 2008])]
        for col in ("g", "loss"):
            r, n = rank_worst(mm, jp, col)
            r2, n2 = rank_worst(no_gfc, jp, col)
            print(f"{jp} {col:4s} 値 {mm.loc[jp, col]:+.3f}  悪い方から {r}/{n}(世界金融危機を除くと {r2}/{n2})")
    lp = local_projection(d)
    lp.to_csv(OUT / "crisis_lp.csv", index=False)
    print(lp.round(3).to_string())


if __name__ == "__main__":
    main()
