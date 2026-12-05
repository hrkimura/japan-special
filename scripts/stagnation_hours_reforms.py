"""3か国の法定労働時間の短縮の比較(stagnation_plan.md §23)。"""
import numpy as np
import pandas as pd

from scripts.stagnation_hours import OUTCOMES
from scripts.stagnation_scm import DONOR_SETS, METHODS, OUT, load_panel, run_one

REFORMS = {"JPN": 1989, "PRT": 1997, "FRA": 2000}
HORIZON = 5
FIT_MAX = 0.03


def donors_for(reforms=REFORMS):
    return [c for c in DONOR_SETS["adh"] if c not in reforms]


def offset_shares(summary, fit_max=FIT_MAX):
    """国・手法ごとの補われた割合。avh と Y/E の両方で当てはまりの基準を満たすものだけ。"""
    rows = []
    for (c, m), g in summary.groupby(["country", "method"]):
        g = g.set_index("outcome")
        ok = g.loc["H/E", "pre_rmspe"] <= fit_max and g.loc["Y/E", "pre_rmspe"] <= fit_max
        gh, ge = g.loc["H/E", "gap_h"], g.loc["Y/E", "gap_h"]
        rows.append({"country": c, "method": m, "fit_ok": ok, "gap_hours": gh, "gap_ye": ge,
                     "offset": (1 - ge / gh) if gh != 0 else np.nan})
    return pd.DataFrame(rows)


def hours_reduced(summary, country, fit_max=FIT_MAX):
    """当てはまりの基準を満たす手法の過半数で、avh の差が −0.03 以下かつ置換の順位が3位以内か。"""
    h = summary[(summary.country == country) & (summary.outcome == "H/E") & (summary.pre_rmspe <= fit_max)]
    if h.empty:
        return False
    hit = (h.gap_h <= -0.03) & (h["rank"] <= 3)
    return bool(hit.sum() > len(h) / 2)


def verdict(shares, reduced=True):
    if not reduced:
        return "労働時間の減少を確認できないので、補われた割合は判定しない"
    s = shares[shares.fit_ok].offset
    if s.empty:
        return "当てはまりの基準を満たす手法がない"
    if (s > 0.5).all():
        return "大部分が補われた"
    if (s < 0.5).all():
        return "大部分が生産の減少になった"
    return "決めきれない"


def main():
    o = load_panel()
    donors = donors_for()
    rows = []
    for c, ty in REFORMS.items():
        for outcome in OUTCOMES:
            for method in METHODS:
                s, g = run_one(o, outcome, method, donors, ty, treated=c)
                jp = g[g.unit == c].set_index("year").gap
                s.update({"country": c, "gap_h": jp.loc[ty + HORIZON]})
                rows.append(s)
                print(f"{c} {ty} {outcome:4s} {method:4s} pre={s['pre_rmspe']:.4f} gap+{HORIZON}={s['gap_h']:+.3f} "
                      f"rank={s['rank']}/{s['n_units']}", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "hours_reforms_summary.csv", index=False)
    sh = offset_shares(summary)
    sh.to_csv(OUT / "hours_reforms_offset.csv", index=False)
    print(sh.round(3).to_string())
    report(summary, sh)


def report(summary, sh):
    for c in REFORMS:
        print(c, verdict(sh[sh.country == c], hours_reduced(summary, c)))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--from-csv"]:
        report(pd.read_csv(OUT / "hours_reforms_summary.csv"), pd.read_csv(OUT / "hours_reforms_offset.csv"))
    else:
        main()
