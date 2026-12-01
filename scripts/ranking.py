"""分析X: 図1と同じデータと方法で、最も外れている国・言語・社会を並べる(記述的)。"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import at_least, loo_mahalanobis, rank_desc

TOP = 10


def composite(S):
    """S: 方法 → 全単位のスコア(大きいほど外れている)。全ての方法に値のある単位について、
    各方法の順位の割合(同じかより極端な単位の数 ÷ 単位の数)と、その平均(総合点、小さいほど外れている)。"""
    units = sorted(set.intersection(*(set(s.dropna().index) for s in S.values())))
    R = pd.DataFrame({m: rank_desc(s.reindex(units)) / len(units) for m, s in S.items()})
    R.insert(0, "総合点", R.mean(axis=1))
    return R.sort_values("総合点", kind="stable")


def tops(S, target):
    """方法ごとの1位の単位(同点は全て)、単位の数、target の順位(同じかより極端な単位の数)。"""
    out = []
    for m, s in S.items():
        s = s.dropna()
        r = int(at_least(s, s[target]).sum()) if target in s.index else None
        out.append({"方法": m, "1位": list(s.index[at_least(s, s.max())]), "単位の数": len(s), "日本の順位": r})
    return out


def saved(data):
    """各スクリプトが書き出した、全単位のスコア。"""
    out = {}
    for f in glob.glob(f"results/unit_scores/{data}__*.csv"):
        out[os.path.basename(f)[len(data) + 2:-4]] = pd.read_csv(f, index_col=0)["score"]
    return out


def country_records(W, target):
    from core import country_level_test
    _, out = country_level_test(W.T, target, tail_frac=0.025, min_n=1, keep_frac=0.5)
    return {"1位・最下位の割合": out["record"][3], "上下の数%に入る割合": out["tail"][3]}


def fao_iso(s):
    """FAOの国名をISO3に直す(統合データと同じM49の対応)。"""
    import integrated as I
    a = pd.read_csv("data/fao/FoodBalanceSheets_E_AreaCodes.csv", encoding="latin-1")
    code = dict(zip(a.Area, a["M49 Code"].astype(str).str.strip("'").astype(int)))
    s = s[s.index.map(lambda n: n in code and code[n] in I.m49)]
    return s.rename(index=lambda n: I.m49[code[n]])


def names():
    """単位のコード → 表示名。"""
    c = pd.read_csv("data/wdi/WDICountry.csv")
    nm = dict(zip(c["Country Code"], c["Short Name"]))
    nm.update(dict(zip(c["2-alpha code"].dropna(), c.loc[c["2-alpha code"].notna(), "Short Name"])))
    nm.update(pd.read_csv("results/wals_scores.csv", index_col=0)["name"].to_dict())
    nm.update(pd.read_csv("data/grambank/grambank-1.0.3/cldf/languages.csv").set_index("ID")["Name"].to_dict())
    for d in ["ea", "sccs"]:
        nm.update(pd.read_csv(f"data/dplace/dplace-dataset-{d}-main/cldf/societies.csv").set_index("ID")["Name"].to_dict())
    return nm


def datasets():
    """データ名 → (方法 → 全単位のスコア)。方法の組は図1と同じ。"""
    import cat_outlier as U
    import fill_matrix as T
    import integrated as M
    from fill_rest import issp_scales
    from issp_analysis import issp_indicators
    ALL = ["SD", "OD", "KPCA", "LOF"]  # LiNGAMは向きの推定が信頼できないため外した
    D = {}
    for name, key in [("WDI", "wdi"), ("V-Dem", "vdem"), ("FAO", "fao")]:
        S = saved(name)
        if name == "FAO":
            S = {m: fao_iso(s) for m, s in S.items()}
        S.update(T.scores(M.build([name], M.COUNTRIES)[0], ALL, T.within(key)))
        S["マハラノビス距離"] = loo_mahalanobis(T.within(key))
        D[name] = S
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T
    S = saved("WVS第7波")
    S.update(T.scores(T.prep(W), ALL, T.within("wvs")))
    S["マハラノビス距離"] = loo_mahalanobis(T.within("wvs"))
    D["WVS第7波"] = S
    for name, path in [("ISSP 2021", "data/issp/ZA8000_v2-0-0.dta"), ("ISSP 2022", "data/issp/ZA10000_v2-0-0.dta")]:
        S = saved(name)
        S.update(T.scores(T.prep(issp_indicators(path)[0].T), ["SD", "OD", "KPCA", "LOF"]))
        F, _ = issp_scales(path)
        S["マハラノビス距離"] = loo_mahalanobis(F)
        D[name] = S
    g = pd.read_stata("data/gps/country.dta").set_index("isocode")
    G = g[["patience", "risktaking", "posrecip", "negrecip", "altruism", "trust"]].dropna()
    Zg = (G - G.mean()) / G.std()
    S = {}  # 1位・最下位は6指標×2枠しかなく大半の国が同点になるため計算しない(fig_layout.FEW_IND)
    S.update(T.scores(Zg, ALL, G))
    S["マハラノビス距離"] = loo_mahalanobis(Zg)
    D["GPS"] = S
    cats = [("WALS", U.wals, "wals_scores"), ("Grambank", U.grambank, "grambank_scores"),
            ("Ethnographic Atlas", lambda: U.dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1), "ea_scores"),
            ("SCCS", lambda: U.dplace("dplace-dataset-sccs-main", "SCCS117", 0.5, 100), None)]
    for name, load, f in cats:
        S, _ = U.scores(load())
        if name == "Grambank":
            del S["平均の不一致率"]  # ①の値の珍しさとほぼ同じ(分析U)
        S["値の珍しさ"] = pd.read_csv(f"results/{f}.csv", index_col=0)["score"] if f else saved("SCCS")["値の珍しさ"]
        D[name] = S
    for name, blocks, cs in [("統合A", M.TIERS["A"], M.COUNTRIES), ("統合B", M.TIERS["B"], M.WVS_C)]:
        raw = {}

        def keep_raw(X):
            raw["X"] = X
            return X.fillna(X.median())
        Z, _ = M.build(blocks, cs, fill=keep_raw)
        S = country_records(raw["X"][Z.columns], "JPN")
        A = pd.read_csv(f"results/integrated_{name[-1]}_allscores.csv", index_col=0)
        S.update(T.scores(Z, ["SD", "OD", "KPCA", "LOF"]))
        S["マハラノビス距離"] = loo_mahalanobis(pd.read_csv(f"results/integrated_{name[-1]}_blockscores.csv", index_col=0))
        D[name] = S
    return D


JAPAN = {"WALS": "jpn", "Grambank": "nucl1643", "Ethnographic Atlas": "Ed5", "SCCS": "SCCS117", "ISSP 2021": "JP",
         "ISSP 2022": "JP"}


def main():
    nm = names()
    out, cells = [], []
    for name, S in datasets().items():
        T = dict(S)
        if name == "FAO":  # 図1と同じく、国のコードに対応しない地域も含めた182地域で数える
            T.update({m: s.rename(index={"Japan": "JPN"}) for m, s in saved("FAO").items()})
        for c in tops(T, JAPAN.get(name, "JPN")):
            c["1位"] = "、".join(f"{nm.get(u, u)} ({u})" for u in c["1位"])
            cells.append({"データ": name, **c})
            print(f"  [{name} × {c['方法']}] 1位 {c['1位']}  日本 {c['日本の順位']}/{c['単位の数']}", flush=True)
        R = composite(S)
        j = JAPAN.get(name, "JPN")
        R.insert(0, "名前", [nm.get(u, u) for u in R.index])
        R.insert(0, "順位", range(1, len(R) + 1))
        R.insert(0, "データ", name)
        out.append(R.rename_axis("単位").reset_index())
        jr = f"{int(R.loc[j, '順位'])}位(総合点 {R.loc[j, '総合点']:.3f})" if j in R.index else "なし"
        print(f"== {name}: 単位 {len(R)}、方法 {len(S)}。日本 {jr}", flush=True)
        for u, x in R.head(TOP).iterrows():
            print(f"  {x['順位']:>2}. {x['名前']} ({u})  総合点 {x['総合点']:.3f}", flush=True)
    pd.concat(out).to_csv("results/ranking.csv", index=False)
    pd.DataFrame(cells).to_csv("results/ranking_cells.csv", index=False)


if __name__ == "__main__":
    main()
