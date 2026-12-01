import numpy as np

from scripts import direction_check as D


def test_direction_share():
    cols = ["geo:a", "x", "y"]
    P = np.zeros((3, 3))  # P[結果, 原因]
    P[1, 0] = 0.9  # geo:a → x
    P[0, 1] = 0.1  # x → geo:a
    P[2, 0] = 0.2  # geo:a → y
    P[0, 2] = 0.6  # y → geo:a
    P[1, 2] = 0.99  # 地形と関係のない辺は数えない
    share, win, n = D.direction_share(P, cols)
    assert np.isclose(share, 1.1 / 1.8) and n == 2 and np.isclose(win, 0.5)


def test_direction_share_no_big_pairs():
    P = np.full((2, 2), 0.1)
    share, win, n = D.direction_share(P, ["geo:a", "x"])
    assert np.isclose(share, 0.5) and n == 0 and np.isnan(win)


def test_direction_share_boundaries():
    cols = ["geo:a", "x", "y"]
    P = np.zeros((3, 3))
    P[1, 0], P[0, 1] = 0.5, 0.0  # ちょうど0.5は数える
    P[2, 0], P[0, 2] = 0.7, 0.7  # 同点は正しい向きの勝ちにしない
    share, win, n = D.direction_share(P, cols)
    assert n == 2 and np.isclose(win, 0.5)
