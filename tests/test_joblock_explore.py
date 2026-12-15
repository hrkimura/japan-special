import numpy as np
import pandas as pd

from scripts.joblock_explore import add_cells, binary_cell


def test_binary_cell():
    c = binary_cell(pd.Series([1.0, 0.0, np.nan]), "x")
    assert list(c[:2]) == ["x1", "x0"] and pd.isna(c.iloc[2])


def test_add_cells():
    d = pd.DataFrame({"dissat": [1.0, 1.0, 0.0, np.nan], "hard": [1.0, 0.0, np.nan, 1.0],
                      "sat": [2.0, 3.0, 5.0, np.nan]})
    o = add_cells(d)
    assert list(o.c_dis[:3]) == ["dis1", "dis1", "dis0"] and pd.isna(o.c_dis.iloc[3])
    assert list(o.dissat_strict[:3]) == [1, 0, 0] and pd.isna(o.dissat_strict.iloc[3])
    assert o.c_strict.iloc[0] == "dis1_hard1" and o.c_strict.iloc[1] == "dis0_hard0"
    assert pd.isna(o.c_strict.iloc[2]) and pd.isna(o.c_strict.iloc[3])
    assert o.c_hard.iloc[3] == "hard1" and pd.isna(o.c_hard.iloc[2])


def test_binary_cell_keeps_index():
    c = binary_cell(pd.Series([1.0, 0.0], index=[10, 20]), "x")
    assert list(c.index) == [10, 20] and c[20] == "x0"
