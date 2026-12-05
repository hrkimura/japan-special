"""合成コントロール分析の図: 日本と合成日本の差(3つの結果変数)と、置換による推論の差。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.stagnation_scm import OUT, OUTCOMES

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
COLORS = {"SCM": "#257de0", "dSCM": "#f47230", "ASCM": "#00b894", "SDID": "#f2a600"}
LABELS = {"Y/N": "一人あたり", "Y/WA": "15〜64歳人口あたり", "Y/H": "総労働時間あたり"}


def plot_gaps(gaps, treat_year, donor_set, path):
    g = gaps[(gaps.treat_year == treat_year) & (gaps.donor_set == donor_set)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, outcome in zip(axes, OUTCOMES):
        h = g[g.outcome == outcome]
        for u, d in h[(h.method == "SCM") & (h.unit != "JPN")].groupby("unit"):
            ax.plot(d.year, d.gap, color="#c8c8c8", lw=0.8, zorder=1)
        for m, c in COLORS.items():
            d = h[(h.method == m) & (h.unit == "JPN")]
            ax.plot(d.year, d.gap, color=c, lw=2, label=m, zorder=3)
        ax.axhline(0, color="#7a7a7a", lw=0.8)
        ax.axvline(treat_year - 0.5, color="#7a7a7a", lw=0.8, ls="--")
        ax.set_title(LABELS[outcome])
        ax.set_xlabel("年")
        ax.grid(axis="y", color="#ececec", lw=0.6)
    axes[0].set_ylabel("日本 − 合成日本(対数)")
    axes[0].plot([], [], color="#c8c8c8", lw=0.8, label="ドナー国の置換(SCM)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    gaps = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("scm_gaps*.csv"))])
    for ty in (1991, 1986):
        for ds in gaps.donor_set.unique():
            plot_gaps(gaps, ty, ds, OUT / f"gaps_{ty}_{ds}.png")




def plot_crisis_paths(lny, episodes_list, lp, path, h=10, japan=(("JPN", 1997), ("JPN", 1992))):
    """各危機の ln y(t+k) - ln y(t-1)(k=-5..h-1)。左は生の値、右は危機前10年の趨勢を引いた値。"""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    ks = np.arange(-5, h)
    jcolors = {japan[0]: "#257de0", japan[1]: "#f47230"}
    for iso, t in [e for e in episodes_list if e not in japan] + list(japan):
        if (iso, t + h - 1) not in lny.index or (iso, t - 1 - h) not in lny.index:
            continue
        base = lny[(iso, t - 1)]
        pre = (base - lny[(iso, t - 1 - h)]) / h
        raw = np.array([lny[(iso, t + k)] - base for k in ks])
        for ax, y in zip(axes, (raw, raw - pre * (ks + 1))):
            if (iso, t) in jcolors:
                ax.plot(ks, y, color=jcolors[(iso, t)], lw=2, zorder=3, label=f"日本({t}年を危機とする)")
            elif iso != "JPN":
                ax.plot(ks, y, color="#c8c8c8", lw=0.8, zorder=1)
    axes[1].plot(lp.h, lp.beta, color="#191919", lw=1.5, ls="--", zorder=2, label="危機の平均の効果(局所射影)")
    for ax, title in zip(axes, ("生の変化", "危機前10年の趨勢を引いた変化")):
        ax.axhline(0, color="#7a7a7a", lw=0.8)
        ax.axvline(-0.5, color="#7a7a7a", lw=0.8, ls=":")
        ax.set_title(title)
        ax.set_xlabel("危機からの年数")
        ax.grid(axis="y", color="#ececec", lw=0.6)
    axes[0].set_ylabel("一人あたり実質GDP(対数、危機の前年=0)")
    axes[0].plot([], [], color="#c8c8c8", lw=0.8, label="他の先進国の危機(1950年以降)")
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    axes[1].legend(h0 + [h1[-1]], l0 + [l1[-1]], frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def crisis_main():
    from scripts.stagnation_crisis import episodes, load_jst
    d = load_jst()
    lp = pd.read_csv(OUT / "crisis_lp.csv")
    plot_crisis_paths(d.set_index(["iso", "year"]).lny, episodes(d), lp, OUT / "crisis_paths.png")


if __name__ == "__main__":
    main()
    crisis_main()


def plot_hours(gaps, path, methods=("SCM", "dSCM", "ASCM", "SDID")):
    labels = {"H/E": "就業者1人あたりの労働時間", "Y/E": "就業者あたり", "Y/H": "総労働時間あたり"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, outcome in zip(axes, ("H/E", "Y/E", "Y/H")):
        h = gaps[gaps.outcome == outcome]
        for u, d in h[(h.method == "SCM") & (h.unit != "JPN")].groupby("unit"):
            ax.plot(d.year, d.gap, color="#c8c8c8", lw=0.8, zorder=1)
        for m in methods:
            d = h[(h.method == m) & (h.unit == "JPN")]
            ax.plot(d.year, d.gap, color=COLORS[m], lw=2, label=m, zorder=3)
        ax.axhline(0, color="#7a7a7a", lw=0.8)
        ax.axvline(1988.5, color="#7a7a7a", lw=0.8, ls="--")
        ax.set_title(labels[outcome])
        ax.set_xlabel("年")
        ax.grid(axis="y", color="#ececec", lw=0.6)
    axes[0].set_ylabel("日本 − 合成日本(対数)")
    axes[0].plot([], [], color="#c8c8c8", lw=0.8, label="ドナー国の置換(SCM)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
