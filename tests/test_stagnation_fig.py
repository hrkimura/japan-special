import numpy as np
import pandas as pd

from scripts.stagnation_fig import plot_gaps


def test_plot_gaps_writes_png(tmp_path):
    rows = []
    for outcome in ("Y/N", "Y/WA", "Y/H"):
        for method in ("SCM", "dSCM", "ASCM", "SDID"):
            for unit in ("JPN", "A", "B"):
                for y in range(1970, 2020):
                    rows.append({"unit": unit, "year": y, "gap": np.sin(y), "outcome": outcome, "method": method,
                                 "treat_year": 1991, "donor_set": "main"})
    p = tmp_path / "g.png"
    plot_gaps(pd.DataFrame(rows), 1991, "main", p)
    assert p.exists() and p.stat().st_size > 10000


def test_plot_crisis_paths_writes_png(tmp_path):
    from scripts.stagnation_fig import plot_crisis_paths
    years = range(1960, 2021)
    idx = pd.MultiIndex.from_product([["JPN", "A"], years])
    lny = pd.Series([0.02 * (y - 1960) for _ in ("JPN", "A") for y in years], index=idx)
    lp = pd.DataFrame({"h": range(11), "beta": np.linspace(0, -0.1, 11)})
    p = tmp_path / "c.png"
    plot_crisis_paths(lny, [("A", 1990)], lp, p)
    assert p.exists() and p.stat().st_size > 10000


def test_plot_crisis_paths_draws_japan_once(tmp_path, monkeypatch):
    import matplotlib.axes
    from scripts.stagnation_fig import plot_crisis_paths
    labels = []
    orig = matplotlib.axes.Axes.plot

    def spy(self, *a, **k):
        labels.append(k.get("label"))
        return orig(self, *a, **k)
    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)
    years = range(1960, 2021)
    lny = pd.Series(0.0, index=pd.MultiIndex.from_product([["JPN", "A"], years]))
    lp = pd.DataFrame({"h": range(11), "beta": np.zeros(11)})
    plot_crisis_paths(lny, [("A", 1990), ("JPN", 1997)], lp, tmp_path / "c.png")
    assert labels.count("日本(1997年を危機とする)") == 2


def test_plot_hours_writes_png(tmp_path):
    from scripts.stagnation_fig import plot_hours
    rows = [{"unit": u, "year": y, "gap": 0.01 * (y - 1989), "outcome": o, "method": m}
            for o in ("H/E", "Y/E", "Y/H") for m in ("SCM", "dSCM", "ASCM", "SDID") for u in ("JPN", "A")
            for y in range(1970, 2020)]
    p = tmp_path / "h.png"
    plot_hours(pd.DataFrame(rows), p)
    assert p.exists() and p.stat().st_size > 10000
