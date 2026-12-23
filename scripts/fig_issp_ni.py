"""続編のnoteの図: ISSP 2013 の「自国は他の多くの国より良い国だ」と、国の特徴からの予測。"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from issp_ni import PATH, shares
from issp_ni_explain import loo_fit, v20_iso3

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "savefig.dpi": 200})
JP, JPL, OTHER, LIGHT, INK, SUB = "#257de0", "#a9cdf5", "#9a9a9a", "#d9d9d9", "#191919", "#666666"
JA = {"BEL": "ベルギー", "TW": "台湾", "HRV": "クロアチア", "CZE": "チェコ", "DNK": "デンマーク", "EST": "エストニア",
      "FIN": "フィンランド", "FRA": "フランス", "GEO": "ジョージア", "DEU": "ドイツ", "HUN": "ハンガリー",
      "ISL": "アイスランド", "IND": "インド", "IRL": "アイルランド", "ISR": "イスラエル", "JPN": "日本", "KOR": "韓国",
      "LVA": "ラトビア", "LTU": "リトアニア", "MEX": "メキシコ", "NOR": "ノルウェー", "PHL": "フィリピン",
      "PRT": "ポルトガル", "RUS": "ロシア", "SVK": "スロバキア", "SVN": "スロベニア", "ZAF": "南アフリカ",
      "ESP": "スペイン", "SWE": "スウェーデン", "CHE": "スイス", "TUR": "トルコ", "GBR": "イギリス", "USA": "米国"}


def strong_iso3():
    d = pd.read_stata(PATH, columns=["V4", "V20"], convert_categoricals=False)
    lab = pd.io.stata.StataReader(PATH).value_labels()["V4"]
    d["V4"] = d["V4"].map(lambda c: lab[c][:2])
    d["WEIGHT"] = pd.read_stata(PATH, columns=["WEIGHT"], convert_categoricals=False)["WEIGHT"]
    s = shares(d.astype({"V20": str}), "V20", ["1"], ["9", "0"])
    c = pd.read_csv("data/wdi/WDICountry.csv").dropna(subset=["2-alpha code"])
    return s.rename(index=dict(zip(c["2-alpha code"], c["Country Code"])))


def main():
    y = v20_iso3().sort_values()
    st = strong_iso3()[y.index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 5.6), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.35})
    col = [JP if k == "JPN" else OTHER for k in y.index]
    a.barh(range(len(y)), y.values, color=[JPL if k == "JPN" else LIGHT for k in y.index], height=0.75)
    a.barh(range(len(y)), st.values, color=col, height=0.75)
    a.set_yticks(range(len(y)), [JA.get(k, k) for k in y.index], fontsize=7.5)
    for t, k in zip(a.get_yticklabels(), y.index):
        if k == "JPN":
            t.set_color(JP)
            t.set_fontweight("bold")
    a.set_xlim(0, 100)
    a.set_xlabel("賛成の割合(%)")
    a.set_title("「自国は他の多くの国より良い国だ」", fontsize=9.5, loc="left", color=INK)
    a.text(98, 1.2, "濃い色: 強く賛成\n薄い色: 賛成", ha="right", va="bottom", fontsize=7.5, color=SUB)
    a.tick_params(axis="y", length=0)

    X = pd.read_csv("results/integrated_A_factors.csv", index_col=0).reindex(y.index).dropna()
    yy = y[X.index]
    p = loo_fit(yy, X, "JPN")
    o = yy.index != "JPN"
    b.plot([0, 100], [0, 100], color=LIGHT, lw=1, zorder=0)
    b.scatter(p[o], yy[o], s=18, color=OTHER, zorder=2)
    b.scatter(p["JPN"], yy["JPN"], s=40, color=JP, zorder=3)
    b.annotate("", xy=(p["JPN"], yy["JPN"]), xytext=(p["JPN"], p["JPN"]),
               arrowprops={"arrowstyle": "->", "color": JP, "lw": 1})
    b.text(p["JPN"] + 2, yy["JPN"], f"日本 {yy['JPN']:.0f}%", color=JP, va="center", fontsize=8.5, fontweight="bold")
    b.text(p["JPN"] - 2, (yy["JPN"] + p["JPN"]) / 2, f"予測 {p['JPN']:.0f}%\n差 +{yy['JPN'] - p['JPN']:.0f}ポイント",
           color=JP, va="center", ha="right", fontsize=7.5)
    pos = {"USA": (1.2, 0, "left"), "GBR": (1.2, 0, "left"), "DEU": (-1.2, 0, "right"), "FRA": (1.2, 0, "left"),
           "KOR": (1.2, 0, "left"), "IND": (-1.2, 0, "right"), "RUS": (0, -3.2, "center")}
    for k, (dx, dy, ha) in pos.items():
        if k in yy.index:
            b.text(p[k] + dx, yy[k] + dy, JA[k], fontsize=7, color=SUB, va="center", ha=ha)
    b.set_xlim(0, 100)
    b.set_ylim(0, 100)
    b.set_xlabel("国の特徴(統合Aの5因子)からの予測(%)")
    b.set_ylabel("実際の賛成の割合(%)")
    b.set_title("国の特徴から予測した値との比較", fontsize=9.5, loc="left", color=INK)
    b.set_aspect("equal")
    fig.savefig("results/figs/issp_better_country.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
