import numpy as np
import pandas as pd

from scripts import category_test as M


def R():
    return pd.DataFrame({"1位・最下位の割合": [0.2, 0.4, 1.0], "上下の数%に入る割合": [0.4, 0.6, 1.0],
                         "LOF": [1.0, 0.2, 0.6], "PCA 直交距離": [np.nan] * 3},
                        index=["A", "B", "C"])


def test_category_scores():
    G = M.category_scores(R())
    assert list(G.columns) == [1, 4]
    assert np.allclose(G[1], [0.3, 0.5, 1.0]) and np.allclose(G[4], [1.0, 0.2, 0.6])


def test_stats():
    a, b = M.stats(R())
    assert np.allclose(a, [0.65, 0.35, 0.8])
    assert np.allclose(b, [0.3, 0.2, 0.6])


def test_rank_p_low():
    s = pd.Series([0.3, 0.2, 0.3, 0.9], index=list("ABCD"))
    assert M.rank_p_low(s, "A") == (3, 0.75)
    assert M.rank_p_low(s, "B") == (1, 0.25)
    assert M.rank_p_low(s, "D") == (4, 1.0)


def test_rank_p_low_float_tie():
    s = pd.Series([0.3, 0.1 + 0.2, 0.5], index=list("ABC"))
    assert M.rank_p_low(s, "A") == (2, 2 / 3)


def test_pc1():
    R = pd.DataFrame({"LOF": [0.1, 0.5, 0.9, 0.3], "PCA 直交距離": [0.2, 0.4, 1.0, 0.25],
                      "値の珍しさ": [np.nan, 0.1, 0.2, 0.3], "名前": list("abcd")}, index=list("ABCD"))
    s, ev, w = M.pc1(R)
    assert list(w.index) == ["LOF", "PCA 直交距離"] and (w > 0).all()
    assert np.isclose((w ** 2).sum(), 1) and 0.5 < ev <= 1
    assert s.idxmin() == "A" and s.idxmax() == "C"
