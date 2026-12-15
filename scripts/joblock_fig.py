"""note記事の図(joblock_plan.md)。値は joblock.py の関数で計算する。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.joblock import CELLS, OECD_OTHERS, OUT, bootstrap, cell_means, cell_shares, country_table, load

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
NAMES = {"AU": "豪州", "AT": "オーストリア", "BE": "ベルギー", "CL": "チリ", "CN": "中国", "TW": "台湾",
         "HR": "クロアチア", "CZ": "チェコ", "DK": "デンマーク", "EE": "エストニア", "FI": "フィンランド",
         "FR": "フランス", "GE": "ジョージア", "DE": "ドイツ", "HU": "ハンガリー", "IS": "アイスランド",
         "IN": "インド", "IL": "イスラエル", "JP": "日本", "LV": "ラトビア", "LT": "リトアニア", "MX": "メキシコ",
         "NZ": "ニュージーランド", "NO": "ノルウェー", "PH": "フィリピン", "PL": "ポーランド", "RU": "ロシア",
         "SK": "スロバキア", "SI": "スロベニア", "ZA": "南アフリカ", "ES": "スペイン", "SR": "スリナム",
         "SE": "スウェーデン", "CH": "スイス", "GB": "英国", "US": "米国", "VE": "ベネズエラ"}
JP_C, OTH_C, GRAY = "#e0457b", "#257de0", "#c8c8c8"
CELL_NAMES = {"sat_easy": "満足・移りやすい", "sat_hard": "満足・移りにくい",
              "dis_easy": "不満・移りやすい", "dis_hard": "不満・移りにくい"}


def bars(ax, s, title, xlabel):
    s = s.sort_values()
    ax.barh(range(len(s)), s.values * 100, color=[JP_C if c == "JP" else GRAY for c in s.index], height=0.72)
    ax.set_yticks(range(len(s)), [NAMES[c] for c in s.index], fontsize=7.5)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)


def fig_dissat(d):
    t = country_table(d, ["dissat"])
    dis = country_table(d[d.dissat == 1], ["search"])
    dis = dis[dis.n >= 30]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 7), gridspec_kw={"width_ratios": [1, 1]})
    bars(a, t.dissat, f"仕事に不満な人の割合({len(t)}か国)", "%")
    bars(b, dis.search, f"不満な人のうち、1年以内に転職先を\n探しそうな人の割合(不満な人が30人以上の{len(dis)}か国)", "%")
    fig.suptitle("日本は不満な人が最も多く、不満な人が最も転職先を探さない", fontsize=11)
    fig.text(0.01, 0.005, "ISSP 2015、20〜64歳の被雇用者、重み付き。不満 = 「少し不満」〜「まったく不満」。",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "note_dissat_search.png", dpi=200)


def cell_stats(d, reps=500):
    j = d[d.country == "JP"]
    oth = d[d.country.isin(OECD_OTHERS)]

    def other_means(x):
        return pd.concat([cell_means(g, "effort", CELLS) for _, g in x.groupby("country")], axis=1).mean(axis=1)

    jm, om = cell_means(j, "effort", CELLS), other_means(oth)
    jb = bootstrap(j, lambda x: cell_means(x, "effort", CELLS), reps).quantile([0.025, 0.975])
    ob = bootstrap(oth, other_means, reps).quantile([0.025, 0.975])
    jp_share = cell_shares(j, CELLS)
    oth_share = pd.concat([cell_shares(g, CELLS) for _, g in oth.groupby("country")], axis=1).mean(axis=1)
    return jm, om, jb, ob, jp_share, oth_share


def fig_cells(d):
    jm, om, jb, ob, js, os_ = cell_stats(d)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for k, (m, q, sh, col, lab, off) in enumerate([(jm, jb, js, JP_C, "日本", -0.18),
                                                  (om, ob, os_, OTH_C, "他のOECD 24か国(国の平均)", 0.18)]):
        y = [i + off for i in range(len(CELLS))]
        ax.barh(y, m.values, height=0.34, color=col, label=lab)
        ax.errorbar(m.values, y, xerr=[m.values - q.loc[0.025].values, q.loc[0.975].values - m.values],
                    fmt="none", ecolor="#444444", lw=1, capsize=2)
        for yi, mi, si, hi in zip(y, m.values, sh.values, q.loc[0.975].values):
            ax.text(hi + 0.04, yi, f"{mi:.2f}(人数の{si * 100:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(range(len(CELLS)), [CELL_NAMES[c] for c in CELLS])
    ax.invert_yaxis()
    ax.set_xlim(1, 4.6)
    ax.set_xlabel("「勤め先が発展するよう、進んで与えられた以上の仕事をしたい」の平均(5段階、5 = 強くそう思う)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="x", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("同じグループ同士ならやる気は日本も他国も同じ。違うのは不満な人の多さ", fontsize=10)
    fig.text(0.01, 0.005, "ISSP 2015、20〜64歳の被雇用者。移りにくい = 今と同じくらい良い仕事を見つけるのが「かなり」「とても」難しい。"
             "横線は95%区間。", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "note_effort_cells.png", dpi=200)


if __name__ == "__main__":
    data = load()
    fig_dissat(data)
    fig_cells(data)
