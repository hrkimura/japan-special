import sys
from pathlib import Path
import math
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.typical import rare_records


def M():
    return pd.DataFrame({"f1": ["a", "a", "a", "b"],
                         "f2": ["x", "x", "y", "y"],
                         "f3": ["p", "p", "q", "r"],
                         "f4": ["s", None, "s", "t"]},
                        index=["A", "B", "C", "D"])


def test_rarest_split_by_holders():
    r = rare_records(M())
    # f1: bが最少(1)。f2: 全値が同数なので除外。f3: q,rが最少(各1)。f4: tが最少(1)、Bは欠測。
    assert r["A"] == 0
    assert r["B"] == 0
    assert math.isclose(r["C"], 1 / 3)          # f3のみ / 有効特徴 f1,f3,f4
    assert math.isclose(r["D"], 3 / 3)
    assert math.isclose(rare_records(M())["B"], 0 / 2)


def test_rarest_tie_counts_fraction():
    m = pd.DataFrame({"f": ["a", "a", "a", "b", "b"]}, index=list("ABCDE"))
    r = rare_records(m)
    assert math.isclose(r["D"], 0.5) and math.isclose(r["E"], 0.5) and r["A"] == 0


def test_frac_threshold_strict():
    m = pd.DataFrame({"f": ["a"] * 19 + ["b"]}, index=[f"u{i}" for i in range(20)])
    assert rare_records(m, 0.05)["u19"] == 0      # 1/20 = 0.05 は 5%未満ではない
    assert rare_records(m, 0.06)["u19"] == 1
    assert rare_records(m, 0.06)["u0"] == 0


def test_no_valid_feature_is_nan():
    m = pd.DataFrame({"f": ["a", "b"], "g": [None, "c"]}, index=["A", "B"])
    r = rare_records(m)
    assert math.isnan(r["A"]) and math.isnan(r["B"])


def test_frac_counts_every_feature():
    m = pd.DataFrame({"f": ["a"] * 19 + ["b"], "g": ["c"] * 19 + ["d"]}, index=[f"u{i}" for i in range(20)])
    assert rare_records(m, 0.06)["u19"] == 1      # 2特徴とも珍しい → 2/2
    m.loc["u19", "g"], m.loc["u18", "g"] = "c", "d"
    assert rare_records(m, 0.06)["u19"] == 0.5
