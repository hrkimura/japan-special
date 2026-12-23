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


LABEL_OFFSET = {"US": (-5, 3), "FI": (5, -1), "LV": (2, 7), "CZ": (-5, -2), "RU": (-5, -9), "PL": (5, -1),
                "HU": (-5, -9), "CN": (5, -4)}


def dissat_search_table(d, min_n=30):
    t = country_table(d, ["dissat"])
    dis = country_table(d[d.dissat == 1], ["search"])
    return t[["dissat"]].join(dis[["search", "n"]], how="inner").query("n >= @min_n")


def fig_dissat(d):
    t = dissat_search_table(d)
    rho = t.dissat.corr(t.search, method="spearman")
    fig, ax = plt.subplots(figsize=(7, 5))
    oth = t.drop("JP")
    ax.scatter(oth.dissat * 100, oth.search * 100, s=36, color=GRAY, edgecolor="white", lw=1, zorder=2)
    ax.scatter(t.loc["JP", "dissat"] * 100, t.loc["JP", "search"] * 100, s=60, color=JP_C,
               edgecolor="white", lw=1, zorder=3)
    for c, r in t.iterrows():
        ax.annotate(NAMES[c], (r.dissat * 100, r.search * 100), xytext=LABEL_OFFSET.get(c, (4, 3)),
                    textcoords="offset points", ha="right" if LABEL_OFFSET.get(c, (4, 3))[0] < 0 else "left",
                    fontsize=7.5 if c != "JP" else 9, color="#555555" if c != "JP" else JP_C)
    ax.set_xlabel("仕事に不満な人の割合(%)")
    ax.set_ylabel("不満な人のうち、1年以内に転職先を探しそうな人の割合(%)")
    ax.set_xlim(0, 30)
    ax.grid(color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("日本は不満な人が最も多く、不満な人が最も転職先を探さない", fontsize=10)
    fig.text(0.01, 0.005, f"ISSP 2015、20〜64歳の被雇用者、重み付き。不満な人が30人以上の{len(t)}か国。"
             f"不満 = 「少し不満」〜「まったく不満」。順位相関 {rho:.2f}。", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "note_dissat_search.png", dpi=200)
    return t, rho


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


def fig_cause():
    c = pd.read_csv(OUT / "cause_oaxaca.csv", index_col=0)
    cb, cd = c[c.model == "B"], c[c.model == "D2"]
    c = c[c.model == "A"]
    p = pd.read_csv(OUT / "piaac_oaxaca.csv", index_col=0)
    pa, pl = p[p.model == "P-A"], p[p.model == "P-L"]
    h = pd.read_csv(OUT / "piaac_health_oaxaca.csv", index_col=0)
    ph = h[h.model == "P-H"]
    rows = [(c, "share", "仕事の条件の本人の評価\n(おもしろい、経営との関係など)", "ISSP"),
            (pa, "share", "頻度や程度で尋ねた仕事の中身\n(裁量、締め切り、学びなど)", "PIAAC"),
            (cb, "期待", "仕事に求めるもの(期待の高さ)", "ISSP"),
            (cd, "移りにくさ", "同じくらい良い仕事の\n見つけにくさ", "ISSP"),
            (pl, "生活満足度", "生活全体の満足度", "PIAAC"),
            (ph, "健康の評価", "自分の健康の評価", "PIAAC")]
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.axvspan(-100, 0, color="#f4f4f4", zorder=0)
    for i, (t, b, lab, src) in enumerate(rows):
        est = [t.loc[b + r, "est"] * 100 for r in "12"]
        lo = min(t.loc[b + r, "lo"] for r in "12") * 100
        hi = max(t.loc[b + r, "hi"] for r in "12") * 100
        col = JP_C if min(est) > 0 else "#7a7a7a"
        ax.plot([lo, hi], [i, i], color="#999999", lw=1.2, zorder=2)
        ax.barh(i, max(est) - min(est), left=min(est), height=0.42, color=col, zorder=3)
        rng = f"{min(est):.0f}〜{max(est):.0f}%".replace("-", "−")
        ax.text(max(hi, 0) + 3, i, rng, va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [f"{r[2]}【{r[3]}】" for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-100, 160)
    ax.axvline(0, color="#444444", lw=0.9)
    ax.axvline(100, color="#444444", lw=0.9, ls="--")
    ax.text(100, -0.75, "100%: 差を全部説明", ha="center", fontsize=7.5, color="#444444")
    ax.text(3, -0.75, "0%: 説明しない", ha="left", fontsize=7.5, color="#444444")
    ax.text(-55, -0.75, "負: 日本の不満はむしろ\n少ないはずと予測される", ha="center", va="center", fontsize=7, color="#666666")
    ax.set_ylim(len(rows) - 0.4, -1.0)
    ax.set_xlabel("日本で不満な人が多いこと(他国との差)のうち、その違いで説明できる割合(%)")
    ax.grid(axis="x", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.005, "棒の幅は、計算の仕方(影響の大きさを他国と日本のどちらから取るか)による結果の幅。細い線は95%区間を含めた幅。"
             "ISSP 2015・PIAAC 2023 の被雇用者。", fontsize=6.3, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "note_cause.png", dpi=200)


if __name__ == "__main__":
    data = load()
    tab, rho = fig_dissat(data)
    print(tab.round(3).sort_values("dissat"), f"順位相関 {rho:.3f}")
    fig_cells(data)
