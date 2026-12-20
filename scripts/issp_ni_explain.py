"""分析AJ〜AM: ISSP 2013 で日本が1位だった「自国は他の多くの国より良い国だ」の説明候補を確かめる。"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from issp_ni import PATH, rank_of, shares

WDI = {"SP.DYN.LE00.IN": ("平均寿命", False), "VC.IHR.PSRC.P5": ("殺人率(対数)", True),
       "NY.GDP.PCAP.PP.KD": ("一人当たりGDP(対数)", True)}
YEARS = [str(y) for y in range(2011, 2016)]
DOMAINS = {"V25": "民主主義の働き", "V26": "国際的な政治的影響力", "V27": "経済的な達成", "V28": "社会保障",
           "V29": "科学技術", "V30": "スポーツ", "V31": "芸術・文学", "V32": "軍", "V33": "歴史",
           "V34": "全ての集団の公平な扱い"}
MISSING = [0, 8, 9]  # 0 は V58 の「自国民ではない」


def wdi_means(W, codes, years):
    """W: WDICSV の形(国コード・指標コード・年の列)。国×指標の、years の平均(欠測は除く)。"""
    x = W[W["Indicator Code"].isin(codes)].set_index(["Country Code", "Indicator Code"])[years]
    return x.mean(axis=1).unstack()


def loo_residual(y, X, key):
    """key を除いて y を X(切片つき)で最小二乗に当てはめ、key の残差と、他の単位の残差の標準偏差、その比。"""
    others = y.index.drop(key)
    A = np.column_stack([np.ones(len(others)), X.loc[others].to_numpy(float)])
    b, *_ = np.linalg.lstsq(A, y.loc[others].to_numpy(float), rcond=None)
    res = y.loc[others].to_numpy(float) - A @ b
    sd = res.std(ddof=A.shape[1])
    r = float(y[key] - np.r_[1.0, X.loc[key].to_numpy(float)] @ b)
    return r, float(sd), r / sd


def fit_quality(y, X):
    """最小二乗(切片つき)の決定係数と、一つ抜きの予測での決定係数(平均で予測するより悪ければ負)。"""
    A = np.column_stack([np.ones(len(y)), X.to_numpy(float)])
    yv = y.to_numpy(float)
    b = np.linalg.lstsq(A, yv, rcond=None)[0]
    ss = ((yv - yv.mean()) ** 2).sum()
    r2 = 1 - ((yv - A @ b) ** 2).sum() / ss
    cv = []
    for i in range(len(yv)):
        k = np.arange(len(yv)) != i
        bi = np.linalg.lstsq(A[k], yv[k], rcond=None)[0]
        cv.append(yv[i] - A[i] @ bi)
    return float(r2), float(1 - (np.square(cv)).sum() / ss)


def outside_range(X, key):
    """key の値が、他の単位の最小〜最大の外にある列の名前。"""
    o = X.drop(key)
    return [c for c in X.columns if X.loc[key, c] > o[c].max() or X.loc[key, c] < o[c].min()]


def loo_fit(y, X, key):
    """key を除いて最小二乗で当てはめた予測値(key 以外は当てはめに使った単位の予測、key は外挿)。"""
    others = y.index.drop(key)
    A = np.column_stack([np.ones(len(others)), X.loc[others].to_numpy(float)])
    b = np.linalg.lstsq(A, y.loc[others].to_numpy(float), rcond=None)[0]
    return pd.Series(np.column_stack([np.ones(len(y)), X.loc[y.index].to_numpy(float)]) @ b, index=y.index)


def ridge_loo(y, X, key, alphas):
    """key を除いた単位で X を標準化してリッジ回帰。罰則は一つ抜き交差検証の二乗誤差が最小の値。
    返り値: key の予測値、key の残差、交差検証の残差の標準偏差、比、選んだ罰則。"""
    others = y.index.drop(key)
    Xo = X.loc[others].to_numpy(float)
    mu, sd = Xo.mean(axis=0), Xo.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Xo - mu) / sd
    yo = y.loc[others].to_numpy(float)
    ym = yo.mean()
    best = None
    for a in alphas:
        H = Z @ np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T)
        n = len(yo)
        Hc = H + np.full((n, n), 1 / n)  # Z は中心化済みなので、罰則のない切片の分を足した hat 行列
        cv = (yo - Hc @ yo) / (1 - np.diag(Hc))
        if best is None or (cv ** 2).mean() < best[0]:
            best = ((cv ** 2).mean(), a, cv)
    _, a, cv = best
    beta = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (yo - ym))
    pred = float(ym + ((X.loc[key].to_numpy(float) - mu) / sd) @ beta)
    r = float(y[key] - pred)
    s = float(cv.std(ddof=1))
    return pred, r, s, r / s, a


def mahal_rank(X, key):
    """key を除いた単位の平均と共分散によるマハラノビス距離で、key が他の単位の中で何番目に遠いか(1が最も遠い)と単位の数。"""
    others = X.index.drop(key)
    Xo = X.loc[others].to_numpy(float)
    mu = Xo.mean(axis=0)
    P = np.linalg.pinv(np.cov(Xo, rowvar=False))
    dist = lambda v: float((v - mu) @ P @ (v - mu))
    dk = dist(X.loc[key].to_numpy(float))
    return int(sum(dist(v) > dk for v in Xo)) + 1, len(X)


def within_spearman(d, a, b, cty="V4"):
    """国ごとに、a と b の順位相関(どちらかが欠測の人は除く)。"""
    x = d[[cty, a, b]].dropna()
    return x.groupby(cty)[[a, b]].apply(lambda g: g[a].corr(g[b], method="spearman"))


def good_not_very_proud(num, cty="V4", w="WEIGHT"):
    """国ごとに、V20 に賛成(1・2)し、V58 で「とても誇りに思う」(1)と答えなかった人の重み付きの割合(%)。
    num は欠測を NaN にした数値の表。どちらかが欠測の人は除く。"""
    x = num.dropna(subset=["V20", "V58"])
    flag = ((x["V20"] <= 2) & (x["V58"] != 1)).astype(float)
    return (flag * x[w]).groupby(x[cty]).sum() / x[w].groupby(x[cty]).sum() * 100


def main():
    d = pd.read_stata(PATH, columns=["V4", "V20", "V21", "V24", "V58"] + list(DOMAINS), convert_categoricals=False)
    lab = pd.io.stata.StataReader(PATH).value_labels()["V4"]
    d["V4"] = d["V4"].map(lambda c: lab[c][:2])
    d["WEIGHT"] = pd.read_stata(PATH, columns=["WEIGHT"], convert_categoricals=False)["WEIGHT"]
    num = d.copy()
    for c in ["V20", "V21", "V24", "V58"] + list(DOMAINS):
        num[c] = num[c].where(~num[c].isin(MISSING))
    na = [9, 0]

    def pct(var, hit, data=d):
        return shares(data.astype({var: str}), var, [str(h) for h in hit], [str(m) for m in na])

    out = []
    v20 = pct("V20", [1, 2])
    print(f"V20 日本 {v20['JP']:.1f}% {rank_of(v20, 'JP')}")

    # AJ
    W = pd.read_csv("data/wdi/WDICSV.csv")
    M = wdi_means(W, list(WDI), YEARS)
    c = pd.read_csv("data/wdi/WDICountry.csv").dropna(subset=["2-alpha code"])
    M = M.rename(index=dict(zip(c["Country Code"], c["2-alpha code"])))
    for k, (_, lg) in WDI.items():
        if lg:
            M[k] = np.log(M[k])
    X = M.reindex(v20.index).dropna()
    y = v20[X.index]
    print(f"[AJ] 国 {len(y)}(除いた: {sorted(set(v20.index) - set(X.index))})")
    r, sd, z = loo_residual(y, X, "JP")
    print(f"  3指標: 日本の予測 {y['JP'] - r:.1f}%、残差 {r:+.1f}、他の国の残差のSD {sd:.1f}、比 {z:.2f} → "
          f"{'実態で説明できる' if abs(z) <= 1 else '実態だけでは説明できない'}")
    q, qcv = fit_quality(y.drop("JP"), X.drop("JP"))
    print(f"  日本を除いた国での当てはまり: 決定係数 {q:.2f}、一つ抜き {qcv:.2f}。日本が範囲外の指標 {outside_range(X, 'JP')}")
    out.append({"分析": "AJ", "項目": "3指標", "日本": r, "比": z, "決定係数": q, "一つ抜きの決定係数": qcv,
                "日本が範囲外": " ".join(outside_range(X, "JP"))})
    for k, (name, _) in WDI.items():
        r1, sd1, z1 = loo_residual(y, X[[k]], "JP")
        print(f"  参考 {name}のみ: 残差 {r1:+.1f}、比 {z1:.2f}")
        out.append({"分析": "AJ", "項目": name, "日本": r1, "比": z1})
    A = np.column_stack([np.ones(len(y)), X.to_numpy(float)])
    b, *_ = np.linalg.lstsq(A, y.to_numpy(float), rcond=None)
    res = pd.Series(y.to_numpy(float) - A @ b, index=y.index).sort_values(ascending=False)
    print("  参考 全体で当てはめた残差の上位:", " ".join(f"{k}{v:+.0f}" for k, v in res.head(6).items()))

    # AK
    for v, name in [("V24", "欠点を認めれば世界は良くなる"), ("V21", "国が間違っていても支持すべき")]:
        s = pct(v, [1, 2])
        rk = rank_of(s, "JP")[0]
        extra = (" → " + ("答え方の癖を除けない" if rk <= 5 else "答え方の癖は主な説明ではない")) if v == "V24" else ""
        print(f"[AK] {name}: 日本 {s['JP']:.1f}% {rk}/{len(s)}位 中央値 {s.median():.1f}%{extra}")
        out.append({"分析": "AK", "項目": name, "日本": s["JP"], "順位": rk})

    # AL
    print("[AL] 分野ごとの誇り(とても+まあ)の日本の順位 / V20との順位相関の日本の順位(大きい順)")
    for v, name in DOMAINS.items():
        s = pct(v, [1, 2])
        rho = within_spearman(num, "V20", v)  # どちらも小さいほど肯定的なので、正の相関が「良い国」と誇りの一致
        print(f"  {name}: 誇り {s['JP']:.0f}% {rank_of(s, 'JP')[0]}位(中央値 {s.median():.0f}%)、"
              f"相関 日本 {rho['JP']:.2f} {rank_of(rho, 'JP')[0]}位(中央値 {rho.median():.2f})")
        out.append({"分析": "AL", "項目": name, "日本": s["JP"], "順位": rank_of(s, "JP")[0],
                    "相関": rho["JP"], "相関の順位": rank_of(rho, "JP")[0]})

    # AM
    s = good_not_very_proud(num)
    print(f"[AM] 良い国だと答え、とても誇りに思うとは答えない人: 日本 {s['JP']:.0f}% {rank_of(s, 'JP')[0]}/{len(s)}位 "
          f"中央値 {s.median():.0f}%")
    out.append({"分析": "AM", "項目": "良い国だがとても誇りではない", "日本": s["JP"], "順位": rank_of(s, "JP")[0]})
    pd.DataFrame(out).to_csv("results/issp2013_explain.csv", index=False)


def v20_iso3():
    """V20 の国ごとの賛成の割合(「分からない」を含む版)を ISO3 の国コードで。"""
    d = pd.read_stata(PATH, columns=["V4", "V20"], convert_categoricals=False)
    lab = pd.io.stata.StataReader(PATH).value_labels()["V4"]
    d["V4"] = d["V4"].map(lambda c: lab[c][:2])
    d["WEIGHT"] = pd.read_stata(PATH, columns=["WEIGHT"], convert_categoricals=False)["WEIGHT"]
    y = shares(d.astype({"V20": str}), "V20", ["1", "2"], ["9", "0"])
    c = pd.read_csv("data/wdi/WDICountry.csv").dropna(subset=["2-alpha code"])
    return y.rename(index=dict(zip(c["2-alpha code"], c["Country Code"])))


def main_factors():
    y0 = v20_iso3()
    out = []
    for name, f in [("AN 統合A 5因子", "results/integrated_A_factors.csv"),
                    ("AP 統合B 5因子(参考)", "results/integrated_B_factors.csv")]:
        X = pd.read_csv(f, index_col=0).reindex(y0.index).dropna()
        y = y0[X.index]
        r, sd, z = loo_residual(y, X, "JPN")
        mr = mahal_rank(X, "JPN")
        print(f"[{name}] 国 {len(y)}(除いた: {sorted(set(y0.index) - set(X.index))})")
        print(f"  日本の予測 {y['JPN'] - r:.1f}%、残差 {r:+.1f}、SD {sd:.1f}、比 {z:.2f} → "
              f"{'国の特徴で説明できる' if abs(z) <= 1 else '国の特徴だけでは説明できない'}。"
              f"日本の遠さ {mr[0]}/{mr[1]}位")
        o = y.index.drop("JPN")
        A = np.column_stack([np.ones(len(o)), X.loc[o].to_numpy(float)])
        b = np.linalg.lstsq(A, y[o].to_numpy(float), rcond=None)[0]
        contrib = b[1:] * (X.loc["JPN"] - X.loc[o].mean())
        print("  日本の予測への寄与(係数×平均からの差):", " ".join(f"因子{k}:{v:+.1f}" for k, v in contrib.items()))
        q, qcv = fit_quality(y.drop("JPN"), X.drop("JPN"))
        print(f"  日本を除いた国での当てはまり: 決定係数 {q:.2f}、一つ抜き {qcv:.2f}。日本が範囲外の因子 {outside_range(X, 'JPN')}")
        out.append({"分析": name, "国": len(y), "予測": y["JPN"] - r, "残差": r, "比": z, "遠さ": mr[0], "決定係数": q,
                    "一つ抜きの決定係数": qcv, "日本が範囲外": " ".join(outside_range(X, "JPN"))})
    parts = [pd.read_csv(f"results/within_{k}_factors.csv", index_col=0).add_prefix(k + ":")
             for k in ["wdi", "vdem", "fao", "geo", "body"]]
    X = pd.concat(parts, axis=1, join="inner").reindex(y0.index).dropna()
    y = y0[X.index]
    pred, r, sd, z, a = ridge_loo(y, X, "JPN", np.logspace(-2, 4, 40))
    mr = mahal_rank(X, "JPN")
    print(f"[AO 分野ごとの因子 {X.shape[1]}個、リッジ] 国 {len(y)}(除いた: {sorted(set(y0.index) - set(X.index))})")
    print(f"  日本の予測 {pred:.1f}%、残差 {r:+.1f}、交差検証の残差のSD {sd:.1f}、比 {z:.2f}、罰則 {a:.3g} → "
          f"{'国の特徴で説明できる' if abs(z) <= 1 else '国の特徴だけでは説明できない'}。日本の遠さ {mr[0]}/{mr[1]}位")
    out.append({"分析": "AO 分野ごとの因子(リッジ)", "国": len(y), "予測": pred, "残差": r, "比": z, "遠さ": mr[0],
                "日本が範囲外": " ".join(outside_range(X, "JPN"))})
    pd.DataFrame(out).to_csv("results/issp2013_factors.csv", index=False)


if __name__ == "__main__":
    main_factors() if sys.argv[1:] == ["factors"] else main()
