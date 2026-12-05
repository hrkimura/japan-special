"""note記事の中心の図: 割る数を変えた1991〜2019年の伸びの国際比較(stagnation_plan.md §25)。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.stagnation_scm import DONORS_MAIN, OUT, load_panel

UNITS = DONORS_MAIN + ["JPN"]
NOTE_OUTCOMES = {"Y/N": "人口1人あたり", "Y/WA": "15〜64歳人口1人あたり", "Y/E": "就業者1人あたり",
                 "Y/H": "労働1時間あたり"}
NAMES = {"AUS": "豪州", "AUT": "オーストリア", "BEL": "ベルギー", "CAN": "カナダ", "CHE": "スイス", "DNK": "デンマーク",
         "ESP": "スペイン", "FIN": "フィンランド", "FRA": "フランス", "GBR": "英国", "GRC": "ギリシャ", "IRL": "アイルランド",
         "ITA": "イタリア", "NLD": "オランダ", "NOR": "ノルウェー", "NZL": "ニュージーランド", "PRT": "ポルトガル",
         "SWE": "スウェーデン", "USA": "米国", "JPN": "日本"}
Y0, Y1 = 1991, 2019


def growth_table(o, units=UNITS, y0=Y0, y1=Y1, outcomes=tuple(NOTE_OUTCOMES)):
    """国×指標の年率の伸び(%、対数差を年数で割る)。o は load_panel の形(対数の水準)。"""
    w = o.set_index(["countrycode", "year"])[list(outcomes)]
    g = (w.xs(y1, level="year").loc[units] - w.xs(y0, level="year").loc[units]) / (y1 - y0) * 100
    if g.isna().any().any():
        raise ValueError(f"欠損: {g.index[g.isna().any(axis=1)].tolist()}")
    return g


def rank_desc(g, outcome, c="JPN"):
    """高い方から何位か(同点は不利な側に数える)。"""
    return int((g[outcome] >= g.loc[c, outcome]).sum()), len(g)


def plot_growth(g, path, highlight="JPN", ref="USA"):
    fig, axes = plt.subplots(1, len(NOTE_OUTCOMES), figsize=(12, 5.2), sharex=True)
    for ax, (k, label) in zip(axes, NOTE_OUTCOMES.items()):
        s = g[k].sort_values()
        colors = ["#e0457b" if c == highlight else "#257de0" if c == ref else "#c8c8c8" for c in s.index]
        ax.barh(range(len(s)), s.values, color=colors, height=0.72)
        ax.set_yticks(range(len(s)), [NAMES.get(c, c) for c in s.index], fontsize=8)
        r, n = rank_desc(g, k, highlight)
        ax.set_title(f"{label}\n日本 {g.loc[highlight, k]:.2f}%({n}か国中{r}位)", fontsize=10)
        ax.axvline(0, color="#7a7a7a", lw=0.8)
        ax.grid(axis="x", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("年率の伸び(%)")
    fig.suptitle(f"実質GDPの伸び {Y0}〜{Y1}年: 何で割るかで日本の順位が変わる", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    from scripts import stagnation_fig  # noqa: F401  フォント設定を共有する
    g = growth_table(load_panel())
    g.to_csv(OUT / "note_growth_1991_2019.csv")
    for k in NOTE_OUTCOMES:
        r, n = rank_desc(g, k)
        print(f"{k:5s} 日本 {g.loc['JPN', k]:.2f}%  米国 {g.loc['USA', k]:.2f}%  順位 {r}/{n}  中央値 {g[k].median():.2f}%")
    plot_growth(g, OUT / "note_growth_1991_2019.png")


if __name__ == "__main__":
    main()
