import numpy as np
import pandas as pd

from scripts import ea_profile as E


def test_share_table_counts_only_units_with_values_and_ref():
    M = pd.DataFrame({"x": ["a", "a", "b", np.nan], "y": [np.nan, "c", "c", "d"]}, index=["t", "u", "v", "w"])
    T = E.share_table(M, "t")
    assert list(T.index) == ["x"]
    assert T.loc["x", "値"] == "a" and np.isclose(T.loc["x", "割合"], 2 / 3) and T.loc["x", "単位の数"] == 3
    T2 = E.share_table(M, "t", ref=["t", "v", "zz"])
    assert np.isclose(T2.loc["x", "割合"], 1 / 2) and T2.loc["x", "単位の数"] == 2
