import numpy as np
import pandas as pd
import pytest

from scripts.stagnation_note import growth_table, plot_growth, rank_desc


def _panel(vals):
    rows = []
    for c, (a, b) in vals.items():
        rows += [{"countrycode": c, "year": 2000, "Y/N": a, "Y/H": 0.0},
                 {"countrycode": c, "year": 2010, "Y/N": b, "Y/H": 0.1}]
    return pd.DataFrame(rows)


def test_growth_is_log_diff_per_year_in_percent():
    g = growth_table(_panel({"A": (1.0, 1.2), "B": (0.0, -0.1)}), units=["A", "B"], y0=2000, y1=2010,
                     outcomes=("Y/N", "Y/H"))
    assert np.isclose(g.loc["A", "Y/N"], 2.0) and np.isclose(g.loc["B", "Y/N"], -1.0)
    assert np.isclose(g.loc["B", "Y/H"], 1.0) and list(g.index) == ["A", "B"]


def test_growth_raises_on_missing():
    p = _panel({"A": (1.0, np.nan)})
    with pytest.raises(ValueError):
        growth_table(p, units=["A"], y0=2000, y1=2010, outcomes=("Y/N",))


def test_rank_desc_ties_count_against():
    g = pd.DataFrame({"x": [3.0, 1.0, 1.0, 0.5]}, index=["A", "JPN", "B", "C"])
    assert rank_desc(g, "x") == (3, 4)
    assert rank_desc(g, "x", "A") == (1, 4)


def test_plot_growth_writes_file(tmp_path):
    from scripts.stagnation_note import NOTE_OUTCOMES
    g = pd.DataFrame({k: [1.0, 2.0, 0.5] for k in NOTE_OUTCOMES}, index=["JPN", "USA", "FRA"])
    plot_growth(g, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0
