import sys
from pathlib import Path
import math

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.issp_ni import rank_of, shares


def D():
    return pd.DataFrame({"V4": ["A", "A", "A", "B", "B", "B"],
                         "q": ["Agree", "Disagree", "Can't choose", "Agree strongly", "Agree", None],
                         "WEIGHT": [2.0, 1.0, 1.0, 1.0, 3.0, 5.0]})


def test_shares_weighted_and_dropped():
    s = shares(D(), "q", ["Agree strongly", "Agree"], [])
    assert math.isclose(s["A"], 50.0)            # 2 / (2+1+1)
    assert math.isclose(s["B"], 100.0)           # 欠測は除く
    s = shares(D(), "q", ["Agree"], ["Can't choose"])
    assert math.isclose(s["A"], 200 / 3)         # 2 / (2+1)
    assert math.isclose(s["B"], 75.0)            # 3 / (1+3)


def test_rank_of_ties_take_upper():
    s = pd.Series({"a": 5.0, "b": 3.0, "c": 3.0, "d": 1.0})
    assert rank_of(s, "c") == (2, 4)
    assert rank_of(s, "a") == (1, 4)
    assert rank_of(s, "d") == (4, 4)


def test_shares_categorical_weight():
    d = D()
    d["WEIGHT"] = d["WEIGHT"].astype("category")
    assert math.isclose(shares(d, "q", ["Agree"], [])["A"], 50.0)
