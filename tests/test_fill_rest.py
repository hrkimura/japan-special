import numpy as np
import pandas as pd

from scripts import fill_rest as W


def test_records_counts_sole_extremes():
    rng = np.random.default_rng(0)
    Z = pd.DataFrame(rng.normal(size=(40, 10)), index=[f"c{i}" for i in range(40)])
    Z.loc["c0"] = 100.0
    res = W.records(Z, "c0")
    assert [r[0] for r in res] == ["1位・最下位の割合", "上下の数%に入る割合"]
    assert res[0][1] == 1 and res[0][2] == 40 and np.isclose(res[0][3], 1 / 40)
    assert res[1][1] == 1
    assert len(W.records(Z, "c0", tail=False)) == 1


def test_mahalanobis_row():
    rng = np.random.default_rng(1)
    F = pd.DataFrame(rng.normal(size=(30, 3)), index=[f"c{i}" for i in range(30)])
    F.loc["c3"] = [5, -5, 5]
    (name, r, n, p), = W.mahalanobis(F, "c3")
    assert name == "マハラノビス距離" and r == 1 and n == 30 and np.isclose(p, 1 / 30)


def test_records_tail_fraction_is_small():
    rng = np.random.default_rng(2)
    Z = pd.DataFrame(rng.normal(size=(40, 30)), index=[f"c{i}" for i in range(40)])
    mid = Z.sub(Z.median()).abs().sum(axis=1).idxmin()
    assert W.records(Z, mid)[1][1] > 1


def test_record_tail_corr():
    rng = np.random.default_rng(3)
    Z = pd.DataFrame(rng.normal(size=(40, 50)), index=[f"c{i}" for i in range(40)])
    from scripts.core import count_extremes
    rec, tail = count_extremes(Z.T, 0.025)
    assert np.isclose(W.record_tail_corr(Z), rec.rank().corr(tail.rank()))
    assert np.isclose(W.record_tail_corr(Z), 1.0)
