import numpy as np
import pandas as pd

from scripts import ranking as X


def test_composite_ranks_and_intersection():
    S = {"a": pd.Series({"u": 3.0, "v": 2.0, "w": 1.0, "x": 9.0}),
         "b": pd.Series({"u": 1.0, "v": 5.0, "w": 0.0})}
    R = X.composite(S)
    assert list(R.index) == ["u", "v", "w"]  # u と v は同点(0.5)で、名前の順
    assert list(R.columns) == ["総合点", "a", "b"]
    assert np.allclose(R.loc["u", ["a", "b"]], [1 / 3, 2 / 3]) and np.allclose(R.loc["v", ["a", "b"]], [2 / 3, 1 / 3])
    assert np.isclose(R.loc["w", "総合点"], 1.0)


def test_composite_ties_count_as_more_extreme_and_nan_dropped():
    S = {"a": pd.Series({"u": 1.0, "v": 1.0, "w": 0.0, "z": np.nan})}
    R = X.composite(S)
    assert np.allclose(R.loc[["u", "v"], "a"], 2 / 3) and list(R.index) == ["u", "v", "w"]


def test_saved_reads_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "results/unit_scores"
    d.mkdir(parents=True)
    pd.Series({"A": 1.0}, name="score").to_csv(d / "WDI__1位・最下位の割合.csv")
    pd.Series({"A": 2.0}, name="score").to_csv(d / "WDI2__x.csv")
    S = X.saved("WDI")
    assert list(S) == ["1位・最下位の割合"] and S["1位・最下位の割合"]["A"] == 1.0


def test_tops_ties_all_units_and_target_rank():
    S = {"a": pd.Series({"u": 3.0, "v": 3.0, "w": 1.0, "J": 2.0, "z": np.nan}),
         "b": pd.Series({"u": 1.0, "w": 5.0})}
    T = X.tops(S, "J")
    assert T[0] == {"方法": "a", "1位": ["u", "v"], "単位の数": 4, "日本の順位": 3}
    assert T[1] == {"方法": "b", "1位": ["w"], "単位の数": 2, "日本の順位": None}


def test_composite_and_tops_use_tolerant_ties():
    S = {"a": pd.Series({"u": 1.0, "v": 1.0 + 1e-15, "w": 0.0})}
    R = X.composite(S)
    assert np.allclose(R.loc[["u", "v"], "a"], 2 / 3)
    T = X.tops(S, "u")
    assert T[0]["1位"] == ["u", "v"] and T[0]["日本の順位"] == 2
