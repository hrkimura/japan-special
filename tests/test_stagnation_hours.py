import numpy as np
import pandas as pd

from scripts.stagnation_hours import decompose


def test_decompose_full_offset_and_identity():
    d = decompose(pd.Series({"H/E": -0.1, "Y/E": 0.0, "Y/H": 0.1}))
    assert np.isclose(d["identity_resid"], 0) and np.isclose(d["offset_share"], 1.0)


def test_decompose_no_offset():
    d = decompose(pd.Series({"H/E": -0.1, "Y/E": -0.1, "Y/H": 0.0}))
    assert np.isclose(d["offset_share"], 0.0)
    d = decompose(pd.Series({"H/E": -0.1, "Y/E": -0.05, "Y/H": 0.02}))
    assert np.isclose(d["identity_resid"], -0.05 + 0.1 - 0.02) and np.isclose(d["offset_share"], 0.5)


def test_decompose_zero_hours_gap():
    assert np.isnan(decompose(pd.Series({"H/E": 0.0, "Y/E": 0.1, "Y/H": 0.1}))["offset_share"])
