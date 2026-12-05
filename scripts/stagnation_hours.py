"""1988年の労働基準法の改正による労働時間の短縮(stagnation_plan.md §20)。"""
import pandas as pd

from scripts.stagnation_scm import DONOR_SETS, METHODS, OUT, load_panel, run_one

OUTCOMES = ["H/E", "Y/E", "Y/H"]
TREAT_YEAR = 1989
YEARS = (1996, 2019)


def decompose(gaps_at_year):
    """gap(Y/E) = gap(H/E) + gap(Y/H) の確認と、労働時間の減少のうち時間あたり生産性で補われた割合。"""
    g = gaps_at_year
    offset = 1 - g["Y/E"] / g["H/E"] if g["H/E"] != 0 else float("nan")
    return {"identity_resid": g["Y/E"] - g["H/E"] - g["Y/H"], "offset_share": offset}


def main():
    o = load_panel()
    rows, gaps_all = [], []
    for outcome in OUTCOMES:
        for method in METHODS:
            s, g = run_one(o, outcome, method, DONOR_SETS["adh"], TREAT_YEAR)
            jp = g[g.unit == "JPN"].set_index("year").gap
            for y in YEARS:
                s[f"gap_{y}"] = jp.loc[y]
            rows.append(s)
            gaps_all.append(g.assign(outcome=outcome, method=method, treat_year=TREAT_YEAR, donor_set="adh"))
            print(f"{outcome:4s} {method:4s} pre={s['pre_rmspe']:.4f} gap1996={s['gap_1996']:+.3f} "
                  f"gap2019={s['gap_2019']:+.3f} rank={s['rank']}/{s['n_units']}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "hours_summary.csv", index=False)
    pd.concat(gaps_all).to_csv(OUT / "hours_gaps.csv", index=False)
    for method in METHODS:
        r = res[res.method == method].set_index("outcome")
        for y in YEARS:
            d = decompose(r[f"gap_{y}"])
            print(f"{method:4s} {y}: 恒等式の残り {d['identity_resid']:+.4f}  時間あたりで補われた割合 {d['offset_share']:.2f}")


if __name__ == "__main__":
    main()
