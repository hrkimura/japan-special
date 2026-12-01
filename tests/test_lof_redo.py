import numpy as np
import pandas as pd

from scripts import lof_redo as L


def test_replace_lof_only_matching_rows():
    old = pd.DataFrame({"方法": ["LOF", "LOF", "SD", None], "順位": [3.0, 5.0, 7.0, np.nan], "単位の数": [10.0] * 3 + [np.nan],
                        "p": [0.3, 0.5, 0.7, np.nan], "データ": ["A", "B", "A", "C"], "補い方": ["x"] * 4})
    new = pd.DataFrame({"方法": ["LOF", "LOF"], "順位": [4, 5], "単位の数": [10, 10], "p": [0.4, 0.5],
                        "データ": ["A", "B"], "補い方": ["x", "x"]})
    out, ch = L.replace_lof(old, new)
    assert list(out.columns) == list(old.columns) and len(out) == 4
    assert out["順位"].tolist()[:3] == [4.0, 5.0, 7.0] and out["p"].tolist()[:3] == [0.4, 0.5, 0.7]
    assert np.isnan(out["順位"].iloc[3])
    assert ch[["データ", "順位", "順位_新"]].values.tolist() == [["A", 3.0, 4]]


def test_zeros():
    s = L.zeros(pd.DataFrame({"a": [1, 2]}, index=["u", "v"]), 5)
    assert s.tolist() == [0.0, 0.0] and list(s.index) == ["u", "v"]
