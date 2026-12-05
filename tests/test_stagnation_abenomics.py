import pandas as pd

from scripts.stagnation_abenomics import from_year, judge


def _s(rows):
    return pd.DataFrame(rows, columns=["pre_rmspe", "gap_last", "rank"])


def test_from_year_drops_earlier_rows():
    o = pd.DataFrame({"year": [1994, 1995, 1996], "x": [1, 2, 3]})
    assert list(from_year(o, 1995).year) == [1995, 1996]


def test_judge_up_down_none():
    assert judge(_s([(0.01, 0.1, 1), (0.01, 0.1, 3), (0.05, -0.1, 1)])) == "固有の上振れ"
    assert judge(_s([(0.01, -0.1, 2), (0.03, -0.1, 1), (0.01, 0.1, 1)])) == "固有の下振れ"
    assert judge(_s([(0.01, 0.1, 1), (0.01, 0.1, 4)])) == "固有の変化は確認できない"
    assert judge(_s([(0.04, 0.1, 1)])) == "当てはまりの基準を満たす手法がない"
    assert judge(_s([(0.01, 0.0, 1), (0.01, 0.0, 1)])) == "固有の変化は確認できない"


def test_judge_down_boundaries():
    assert judge(_s([(0.01, -0.1, 3), (0.01, -0.1, 3)])) == "固有の下振れ"
    assert judge(_s([(0.01, -0.1, 4), (0.01, -0.1, 4)])) == "固有の変化は確認できない"
    assert judge(_s([(0.01, -0.1, 1), (0.01, 0.1, 9)])) == "固有の変化は確認できない"


def test_plot_periods_writes_file(tmp_path):
    from scripts.stagnation_abenomics import plot_periods
    from scripts.stagnation_note import NOTE_OUTCOMES
    desc = pd.DataFrame([{"period": p, "outcome": k, "jpn": 1.0, "median": 0.8, "rank": 3}
                         for k in NOTE_OUTCOMES for p in ("2000-2012", "2012-2019")])
    plot_periods(desc, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0
