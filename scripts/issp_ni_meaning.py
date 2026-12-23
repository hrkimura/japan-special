"""分析AQ〜AT: 「自国は他の多くの国より良い国だ」(V20)の日本の高さの原因を探る。"""
import itertools
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from issp_ni import PATH, rank_of, shares
from issp_ni_explain import DOMAINS, MISSING, WDI, YEARS, v20_iso3, wdi_means, within_spearman

CHAUV = ["V19", "V21"]
INTERVIEWER = set(range(10, 25)) | {52, 60}
SELF = set(range(30, 42))
ISM_YEAR = re.compile(r"\((\d{4})\)")


def corr_gap(num, target, chauv, domains, cty="V4"):
    """国ごとに、target と各項目の順位相関の、chauv の平均・domains の平均と、その差(domains − chauv)。"""
    r = pd.DataFrame({v: within_spearman(num, target, v, cty) for v in chauv + domains})
    out = pd.DataFrame({"C": r[chauv].mean(axis=1), "D": r[domains].mean(axis=1)})
    out["差"] = out["D"] - out["C"]
    return out, r


def mode_kind(m):
    """MODE の値を「調査員」「自記式」に分ける。どちらでもない値は None。"""
    return "調査員" if m in INTERVIEWER else "自記式" if m in SELF else None


def within_mode_gaps(d, var, hit, drop, min_share=0.1, cty="V4"):
    """調査員と自記式の両方が min_share 以上いる国で、var が hit の割合の差(自記式 − 調査員、ポイント)。"""
    x = d.assign(_k=d["MODE"].map(mode_kind)).dropna(subset=["_k"])
    share = x.groupby(cty)["_k"].value_counts(normalize=True).unstack(fill_value=0)
    both = share[(share.get("調査員", 0) >= min_share) & (share.get("自記式", 0) >= min_share)].index
    g = {}
    for c in both:
        s = shares(x[x[cty] == c], var, hit, drop, cty="_k")
        g[c] = s["自記式"] - s["調査員"]
    return pd.Series(g, dtype=float)


def main_mode(d, cty="V4"):
    """国ごとの主な(過半数の)調査方法。過半数の方法がない国は None。"""
    k = d["MODE"].map(mode_kind)
    sh = k.groupby(d[cty]).value_counts(normalize=True).unstack(fill_value=0)
    return sh.apply(lambda r: r.idxmax() if r.max() > 0.5 else None, axis=1)


def ism_table(html):
    """国民性調査の集計表のページから、調査年×選択肢の割合の表。実施していない年(×)は除き、「-」は NaN。"""
    text = re.sub(r"<[^>]+>", "|", html.replace("<tr", "\n<tr"))
    rows = [[c.strip() for c in re.split(r"\|+", line) if c.strip() and c.strip() != "&nbsp;"]
            for line in text.splitlines()]
    head = next(r for r in rows if r and r[0] == "問")
    out = {}
    for r in rows:
        m = ISM_YEAR.search(r[0]) if r else None
        if m and len(r) > 1 and r[1] != "×":
            out[int(m.group(1))] = pd.to_numeric(pd.Series(r[2:2 + len(head) - 1]), errors="coerce").tolist()
    return pd.DataFrame(out, index=head[1:]).T.sort_index()


def wdi_series(W, country, code):
    """WDICSV の形の表から、1か国・1指標の年ごとの値(年は整数)。"""
    s = W[(W["Country Code"] == country) & (W["Indicator Code"] == code)].iloc[0, 4:]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = s.index.astype(int)
    return s


def growth(s, years, lag=5):
    """各年の、lag 年前からの伸び(%)。"""
    return pd.Series({y: (s[y] / s[y - lag] - 1) * 100 for y in years})


def resid_on(y, x, key):
    """key を除いた単位で y を x に直線で当てはめたときの、全単位の残差。"""
    o = y.index != key
    b = np.polyfit(x[o], y[o], 1)
    return y - np.polyval(b, x)


def next_to(x, key, k, largest):
    """x で key に次ぐ k 個の単位(largest なら大きい順、でなければ小さい順)。欠測は除く。"""
    o = x.drop(key).dropna()
    return (o.nlargest(k) if largest else o.nsmallest(k)).index.tolist()


def spearman_null_abs(n, q=0.95):
    """順位相関が0のとき、n 点の |順位相関| の q 分位点(全ての並べ替えで厳密に)。"""
    perms = np.array(list(itertools.permutations(range(n))), dtype=float)
    d2 = ((perms - np.arange(n)) ** 2).sum(axis=1)
    return float(np.quantile(np.abs(1 - 6 * d2 / (n * (n * n - 1))), q))


def main():
    cols = ["V4", "V20", "MODE", "DEGREE"] + CHAUV + list(DOMAINS)
    d = pd.read_stata(PATH, columns=cols, convert_categoricals=False)
    lab = pd.io.stata.StataReader(PATH).value_labels()["V4"]
    d["V4"] = d["V4"].map(lambda c: lab[c][:2])
    d["WEIGHT"] = pd.read_stata(PATH, columns=["WEIGHT"], convert_categoricals=False)["WEIGHT"]
    num = d.copy()
    for c in ["V20"] + CHAUV + list(DOMAINS):
        num[c] = num[c].where(~num[c].isin(MISSING))
    ds = d.astype({"V20": str})
    hit, drop = ["1", "2"], ["9", "0"]
    out = []

    g, r = corr_gap(num, "V20", CHAUV, list(DOMAINS))
    k = rank_of(g["差"], "JP")
    verdict = ("優越の主張より国の実績の評価として答えている" if k[0] <= 5 else
               "むしろ優越の主張と結びついている" if k[0] >= k[1] - 4 else "意味の違いは見られない")
    print(f"[AQ] 差(D−C) 日本 {g.loc['JP', '差']:.3f} 順位 {k} 中央値 {g['差'].median():.3f} → {verdict}")
    print(f"  C 日本 {g.loc['JP', 'C']:.3f} 順位 {rank_of(g['C'], 'JP')} 中央値 {g['C'].median():.3f}; "
          f"D 日本 {g.loc['JP', 'D']:.3f} 順位 {rank_of(g['D'], 'JP')} 中央値 {g['D'].median():.3f}")
    for v in CHAUV + list(DOMAINS):
        print(f"  {v} {DOMAINS.get(v, '')}: 日本 {r.loc['JP', v]:.3f} 順位 {rank_of(r[v], 'JP')} 中央値 {r[v].median():.3f}")
        out.append(("AQ", v, r.loc["JP", v], *rank_of(r[v], "JP"), r[v].median()))
    for c in ["C", "D", "差"]:
        out.append(("AQ", c, g.loc["JP", c], *rank_of(g[c], "JP"), g[c].median()))
    print("  差の上位:", g["差"].sort_values(ascending=False).head(6).round(3).to_dict())
    v20 = shares(ds, "V20", hit, drop)
    adj = resid_on(g["差"], v20[g.index], "JP")
    g19 = r[list(DOMAINS)].mean(axis=1) - r["V19"]
    print(f"  事後の確認: 賛成の割合で補正した差 日本 {rank_of(adj, 'JP')}; C を V19 だけにした差 日本 {rank_of(g19, 'JP')}")
    out += [("AQ", "補正した差", adj["JP"], *rank_of(adj, "JP"), adj.median()),
            ("AQ", "V19だけの差", g19["JP"], *rank_of(g19, "JP"), g19.median())]

    mg = within_mode_gaps(ds, "V20", hit, drop)
    same = (mg > 0).all() or (mg < 0).all()
    verdict = "自記式で賛成が増える傾向がある" if same and (mg.abs() >= 5).all() and (mg > 0).all() else \
        "自記式で賛成が減る傾向がある" if same and (mg.abs() >= 5).all() else "国の中の比較では方法の差は見られない"
    print(f"[AR] 国の中の差(自記式−調査員): {mg.round(1).to_dict()} → {verdict}")
    for c, v in mg.items():
        out.append(("AR", c, v, None, None, None))
    mm = main_mode(d)
    for kind in ["調査員", "自記式"]:
        s = v20[mm[mm == kind].index]
        print(f"  主な方法が{kind}の国 {len(s)}: 中央値 {s.median():.1f}")
        out.append(("AR", f"主な方法が{kind}の国の中央値", s.median(), None, len(s), None))
    gb = shares(ds[ds["V4"] == "GB"], "V20", hit, drop, cty="MODE")
    print(f"  英国の方法別(30 調査員が同席、31 配布回収、32 配布郵送): {gb.round(1).to_dict()}")
    out += [("AR", f"英国 MODE {m}", v, None, None, None) for m, v in gb.items()]
    print("  MODE 31 の国:", d.loc[d["MODE"] == 31, "V4"].value_counts().to_dict())

    e = ds[ds["DEGREE"] != 9]
    hi = shares(e[e["DEGREE"] >= 5], "V20", hit, drop)
    lo = shares(e[e["DEGREE"] <= 4], "V20", hit, drop)
    k = rank_of(hi, "JP")
    verdict = ("知識の不足だけでは説明できない" if k[0] == 1 else
               "知識の不足と矛盾しない" if k[0] >= 4 else "どちらとも言えない")
    gap = (hi - lo).dropna()
    print(f"[AS] 高等教育の層 日本 {hi['JP']:.1f}% 順位 {k} 中央値 {hi.median():.1f}(2位 {hi.drop('JP').idxmax()} "
          f"{hi.drop('JP').max():.1f}) → {verdict}")
    print(f"  それ以外 日本 {lo['JP']:.1f}% 順位 {rank_of(lo, 'JP')}; 差 日本 {gap['JP']:+.1f} 順位 {rank_of(gap, 'JP')} "
          f"中央値 {gap.median():+.1f}")
    hi4 = shares(e[e["DEGREE"] >= 4], "V20", hit, drop)
    print(f"  参考 DEGREE 4 以上(日本の短大を含む) 日本 {hi4['JP']:.1f}% 順位 {rank_of(hi4, 'JP')} "
          f"2位 {hi4.drop('JP').max():.1f}")
    out.append(("AS", "DEGREE4以上", hi4["JP"], *rank_of(hi4, "JP"), hi4.median()))
    out += [("AS", "高等教育", hi["JP"], *k, hi.median()), ("AS", "それ以外", lo["JP"], *rank_of(lo, "JP"), lo.median()),
            ("AS", "差", gap["JP"], *rank_of(gap, "JP"), gap.median())]

    t = ism_table(open("papers/ism/9_6_all.htm", encoding="utf-8").read())
    W = pd.read_csv("data/wdi/WDICSV.csv")
    gdp = {c: wdi_series(W, c, "NY.GDP.PCAP.KD") for c in ["JPN", "USA"]}
    ratio = (gdp["JPN"] / gdp["USA"]).dropna()
    yrs = [y for y in t.index if y in ratio.index]
    sup = t.loc[yrs, "すぐれている"]
    rho = sup.corr(ratio[yrs], method="spearman")
    verdict = ("米国と比べた経済的な位置とともに上下している" if rho >= 0.6 else
               "経済的な位置とは連動していない" if rho <= 0.2 else "はっきりしない")
    gr = growth(wdi_series(W, "JPN", "NY.GDP.MKTP.KD"), [y for y in yrs if y - 5 >= 1960])
    rho2 = sup[gr.index].corr(gr, method="spearman")
    print(f"[AT] 調査年 {yrs}")
    print("  すぐれている:", sup.to_dict())
    print("  日米比:", ratio[yrs].round(3).to_dict())
    print(f"  スピアマン(日米比) {rho:.2f} → {verdict}; 参考 前5年の伸び {rho2:.2f}(n={len(gr)})")
    null = spearman_null_abs(len(yrs))
    print(f"  相関0のときの |順位相関| の95%点(n={len(yrs)}): {null:.2f}")
    out.append(("AT", "相関0の95%点", null, None, len(yrs), None))
    out += [("AT", "日米比との相関", rho, None, len(yrs), None), ("AT", "前5年の伸びとの相関", rho2, None, len(gr), None)]
    out += [("AT", f"すぐれている{y}", v, None, None, None) for y, v in t["すぐれている"].items()]
    sci = ism_table(open("papers/ism/9_12_all.htm", encoding="utf-8").read())
    print("  #9.12 科学技術 非常によい+ややよい:", (sci["非常によい"] + sci["ややよい"]).to_dict())

    y3 = v20_iso3()
    X = wdi_means(W, list(WDI), YEARS).reindex(y3.index)
    for code, largest in [("SP.DYN.LE00.IN", True), ("VC.IHR.PSRC.P5", False)]:
        nb = next_to(X[code], "JPN", 3, largest)
        o = X[code].drop("JPN").dropna()
        rho = y3[o.index].corr(o, method="spearman")
        print(f"[AU] {code}: 日本 {X.loc['JPN', code]:.2f}、日本に次ぐ国 "
              + ", ".join(f"{c} {X.loc[c, code]:.2f}({y3[c]:.0f}%)" for c in nb) + f"; 日本を除く順位相関 {rho:.2f}(n={len(o)})")
        out += [("AU", f"{code} {c}", y3[c], None, X.loc[c, code], None) for c in nb]
        out.append(("AU", f"{code} 順位相関", rho, None, len(o), None))
    pd.DataFrame(out, columns=["分析", "項目", "日本", "順位", "数", "中央値"]).to_csv(
        "results/issp2013_meaning.csv", index=False)


if __name__ == "__main__":
    main()
