import numpy as np

from scripts import null_threshold as N


def test_permute_columns_keeps_values_and_breaks_rows():
    X = np.arange(40, dtype=float).reshape(20, 2)
    Y = N.permute_columns(X, np.random.default_rng(0))
    assert Y.shape == X.shape
    assert sorted(Y[:, 0]) == sorted(X[:, 0]) and sorted(Y[:, 1]) == sorted(X[:, 1])
    assert not np.array_equal(Y[:, 0], X[:, 0]) and not np.array_equal(Y[:, 0] + 1, Y[:, 1])


def test_threshold_mean_false_edges_below_one():
    P = np.zeros((2, 2, 2))
    P[0, 0, 1], P[0, 1, 0], P[1, 0, 1] = 0.75, 0.62, 0.55
    # 偶然の辺の数の平均: 0.50〜0.55 で (2+1)/2=1.5、0.56〜0.62 で (2+0)/2=1.0、0.63〜0.75 で 0.5
    assert N.threshold(P) == 0.63
    assert N.threshold(np.ones((1, 2, 2))) is None
    assert N.threshold(np.zeros((1, 2, 2))) == 0.5
