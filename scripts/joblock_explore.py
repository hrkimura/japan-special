"""joblock.py の結果を見た後の探索(joblock_plan.md §7)。"""
import numpy as np
import pandas as pd

from scripts.joblock import OECD_OTHERS, OUT, bootstrap, country_table, decompose, load, rank_desc


def binary_cell(x, prefix):
    return pd.Series(np.where(x == 1, f"{prefix}1", f"{prefix}0"), index=x.index).where(x.notna())


def add_cells(d):
    d = d.copy()
    d["c_dis"] = binary_cell(d.dissat, "dis")
    d["c_hard"] = binary_cell(d.hard, "hard")
    strict = (d.sat <= 2).astype(float).where(d.sat.notna())
    d["dissat_strict"] = strict
    both = strict.notna() & d.hard.notna()
    d["c_strict"] = (binary_cell(strict, "dis") + "_" + binary_cell(d.hard, "hard")).where(both)
    return d


def main(reps=1000):
    d = add_cells(load())
    lines = ["# 探索(結果を見た後)", ""]
    specs = [("不満だけ", "c_dis", ["dis0", "dis1"]),
             ("移りにくさだけ", "c_hard", ["hard0", "hard1"]),
             ("強い不満(とても・完全に不満)×難しい", "c_strict",
              ["dis0_hard0", "dis0_hard1", "dis1_hard0", "dis1_hard1"])]
    for name, col, cells in specs:
        r = decompose(d, "effort", cells, col=col)
        q = bootstrap(d, lambda x: decompose(x, "effort", cells, col=col), reps).quantile([0.025, 0.975])
        lines.append(f"やる気の分解({name}): 説明割合 方向1 {r['share1']:.3f} [{q.share1.iloc[0]:.3f}, {q.share1.iloc[1]:.3f}]、"
                     f"方向2 {r['share2']:.3f} [{q.share2.iloc[0]:.3f}, {q.share2.iloc[1]:.3f}]")
    tab = country_table(d, ["dissat_strict"])
    lines.append(f"強い不満の割合: 日本 {tab.loc['JP', 'dissat_strict']:.3f}、{rank_desc(tab.dissat_strict, 'JP'):.0f}/{len(tab)}位、"
                 f"比較群平均 {tab.loc[OECD_OTHERS, 'dissat_strict'].mean():.3f}")
    dis = d[d.dissat == 1]
    t2 = country_table(dis, ["search", "stay", "effort"])
    t2 = t2[t2.n >= 30]
    lines += ["", f"## 不満な人の中で(n≥30の{len(t2)}か国)"]
    for c in ["search", "stay", "effort"]:
        lines.append(f"{c}: 日本 {t2.loc['JP', c]:.3f}(n={t2.loc['JP', 'n']:.0f})、大きい方から {rank_desc(t2[c], 'JP'):.0f}/{len(t2)}位、"
                     f"比較群平均 {t2.loc[t2.index.intersection(OECD_OTHERS), c].mean():.3f}")
    sat = d[d.dissat == 0]
    t3 = country_table(sat, ["effort", "search"])
    lines.append(f"満足(不満でない)人のやる気: 日本 {t3.loc['JP', 'effort']:.3f}、{rank_desc(t3.effort, 'JP'):.0f}/{len(t3)}位、"
                 f"比較群平均 {t3.loc[OECD_OTHERS, 'effort'].mean():.3f}")
    j = d[d.country == "JP"]
    lines += ["", "## 日本の満足度の回答の分布(重み付き、8−v44: 7=完全に満足)",
              (j.groupby("sat").w.sum() / j.w[j.sat.notna()].sum()).round(3).to_string(),
              "比較群(国の単純平均)",
              pd.concat([(g.groupby("sat").w.sum() / g.w[g.sat.notna()].sum()) for c, g in d.groupby("country")
                         if c in OECD_OTHERS], axis=1).mean(axis=1).round(3).to_string()]
    (OUT / "explore.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
