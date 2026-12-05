"""アベノミクスの前後(stagnation_plan.md §27)。"""
import pandas as pd

from scripts.stagnation_note import NOTE_OUTCOMES, growth_table, rank_desc
from scripts.stagnation_scm import DONOR_SETS, METHODS, OUT, load_panel, run_one

PERIODS = [(2000, 2012), (2012, 2019)]
TREAT = 2013
PRE_STARTS = {"main": 1995, "alt": 2000}
SCM_OUTCOMES = ["Y/N", "Y/WA", "Y/H"]
FIT_MAX = 0.03


def from_year(o, start):
    """run_one は FIRST_YEAR 以降の行を使うので、処置前の始まりを遅らせるには前の年を落とす。"""
    return o[o.year >= start]


def judge(s, fit_max=FIT_MAX):
    """1つの結果変数の4手法の要約(pre_rmspe, gap_last, rank)から§27の判定を返す。"""
    ok = s[s.pre_rmspe <= fit_max]
    if ok.empty:
        return "当てはまりの基準を満たす手法がない"
    half = len(ok) / 2
    if ((ok.gap_last > 0) & (ok["rank"] <= 3)).sum() > half:
        return "固有の上振れ"
    if ((ok.gap_last < 0) & (ok["rank"] <= 3)).sum() > half:
        return "固有の下振れ"
    return "固有の変化は確認できない"


def main():
    o = load_panel()
    rows = []
    for y0, y1 in PERIODS:
        g = growth_table(o, y0=y0, y1=y1)
        for k in NOTE_OUTCOMES:
            r, n = rank_desc(g, k)
            rows.append({"period": f"{y0}-{y1}", "outcome": k, "jpn": g.loc["JPN", k], "usa": g.loc["USA", k],
                         "median": g[k].median(), "rank": r, "n": n})
    desc = pd.DataFrame(rows)
    desc.to_csv(OUT / "abenomics_growth.csv", index=False)
    print(desc.round(2).to_string())
    donors = DONOR_SETS["adh"]
    out, gaps = [], []
    for tag, start in PRE_STARTS.items():
        oo = from_year(o, start)
        for outcome in SCM_OUTCOMES:
            for m in METHODS:
                s, g = run_one(oo, outcome, m, donors, TREAT)
                s.update({"pre_start": start})
                out.append(s)
                gaps.append(g.assign(outcome=outcome, method=m, pre_start=start))
                print(f"{tag} {outcome:4s} {m:4s} pre={s['pre_rmspe']:.4f} gap2019={s['gap_last']:+.3f} "
                      f"rank={s['rank']}/{s['n_units']}", flush=True)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "abenomics_scm.csv", index=False)
    pd.concat(gaps).to_csv(OUT / "abenomics_gaps.csv", index=False)
    for (start, outcome), s in summ.groupby(["pre_start", "outcome"]):
        print(start, outcome, judge(s))


if __name__ == "__main__":
    main()


def plot_periods(desc, path):
    import matplotlib.pyplot as plt

    from scripts import stagnation_fig  # noqa: F401  フォント設定を共有する
    fig, axes = plt.subplots(1, len(NOTE_OUTCOMES), figsize=(11, 3.4), sharey=True)
    for ax, (k, label) in zip(axes, NOTE_OUTCOMES.items()):
        d = desc[desc.outcome == k].reset_index(drop=True)
        x = range(len(d))
        ax.bar([i - 0.2 for i in x], d.jpn, width=0.38, color="#e0457b", label="日本")
        ax.bar([i + 0.2 for i in x], d["median"], width=0.38, color="#c8c8c8", label="20か国の中央値")
        for i, r in d.iterrows():
            ax.text(i - 0.2, max(r.jpn, 0) + 0.05, f"{r['rank']}位", ha="center", fontsize=8)
        ax.set_xticks(list(x), [p.replace("-", "〜") for p in d.period])
        ax.set_title(label, fontsize=10)
        ax.axhline(0, color="#7a7a7a", lw=0.8)
        ax.grid(axis="y", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("年率の伸び(%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
