import numpy as np
import pandas as pd
import pytest

from scripts import wvs_question_weight as M


def test_question_of_and_sizes():
    assert M.question_of("Q45=1") == "Q45" and M.question_of("Q12:mean") == "Q12" and M.question_of("Q7") == "Q7"
    k = M.question_sizes(["Q1=1", "Q1=2", "Q1=3", "Q2:mean", "Q3=1", "Q3=2"])
    assert k.tolist() == [3, 3, 3, 1, 2, 2]


def test_weighted_extremes():
    W = pd.DataFrame({"A": [3.0, 1.0, 5.0], "B": [1.0, 1.0, np.nan], "C": [2.0, 0.0, 4.0]}, index=["i", "j", "k"])
    w = pd.Series({"i": 1.0, "j": 0.5, "k": 0.25})
    rec, tail = M.weighted_extremes(W, w, 0.34)
    # i: A最大・B最小 / j: 最大はAとBの同点で0.5×0.5ずつ、C最小 / k: A最大、C最小
    assert rec["A"] == pytest.approx((1 + 0.25 + 0.25) / 1.75)
    assert rec["B"] == pytest.approx((1 + 0.25) / 1.5)
    assert rec["C"] == pytest.approx((0.5 + 0.25) / 1.75)
    # k=0.34×n: n=3 なら1位・最下位だけ、n=2(k) なら誰も入らない。同順位は後ろの順位
    assert tail["A"] == pytest.approx(1 / 1.75) and tail["B"] == pytest.approx(1 / 1.5)
    assert tail["C"] == pytest.approx(0.5 / 1.75)


def test_weighted_extremes_skips_empty_row():
    W = pd.DataFrame({"A": [np.nan, 2.0], "B": [np.nan, 1.0]}, index=["i", "j"])
    rec, _ = M.weighted_extremes(W, pd.Series({"i": 1.0, "j": 1.0}), 0.5)
    assert rec.tolist() == [1.0, 1.0]


def test_weight_columns():
    Z = pd.DataFrame({"Q1=1": [1.0, -1.0], "Q1=2": [2.0, -2.0], "Q2:mean": [3.0, -3.0]})
    out = M.weight_columns(Z, M.question_sizes(Z.columns))
    assert np.allclose(out["Q1=1"], [1 / np.sqrt(2), -1 / np.sqrt(2)]) and np.allclose(out["Q2:mean"], [3.0, -3.0])


def test_japan_rank():
    assert M.japan_rank(pd.Series({"A": 3.0, "JPN": 2.0, "B": 2.0 - 1e-12, "C": 1.0})) == 3


def test_weighted_tail_boundaries():
    # n=4、tail_frac=0.25 なら k=1 ちょうど(1位と最下位は「k以下」で入る)
    W = pd.DataFrame({"A": [4.0, 4.0], "B": [3.0, 1.0], "C": [2.0, 2.0], "D": [1.0, 3.0]}, index=["i", "j"])
    w = pd.Series({"i": 1.0, "j": 0.5})
    _, tail = M.weighted_extremes(W, w, 0.25)
    assert tail["A"] == pytest.approx(1.5 / 1.5) and tail["D"] == pytest.approx(1 / 1.5)
    assert tail["B"] == pytest.approx(0.5 / 1.5) and tail["C"] == 0
    # 同点の1位は順位を後ろ(max)で数える: n=3、k=1.6 で、2か国の同点1位(平均1.5、max 2)は入らない
    V = pd.DataFrame({"A": [5.0], "B": [5.0], "C": [1.0]}, index=["i"])
    _, tail = M.weighted_extremes(V, pd.Series({"i": 1.0}), 1.6 / 3)
    assert tail["A"] == 0 and tail["C"] == 1


def test_weight_columns_aligns_by_name():
    Z = pd.DataFrame({"Q2:mean": [3.0, -3.0], "Q1=1": [1.0, -1.0], "Q1=2": [2.0, -2.0]})
    k = pd.Series({"Q1=1": 2, "Q1=2": 2, "Q2:mean": 1})
    out = M.weight_columns(Z, k)
    assert np.allclose(out["Q2:mean"], [3.0, -3.0]) and np.allclose(out["Q1=2"], [2 / np.sqrt(2), -2 / np.sqrt(2)])
