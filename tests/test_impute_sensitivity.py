import numpy as np
import pandas as pd
import pytest

from scripts import impute_sensitivity as V
complete_columns = V.complete_columns


def test_fills_order_and_seeds():
    F = V.fills(False)
    names = [n for n, _ in F]
    assert names[0] == "元の方法" and F[0][1] is None
    assert names[1:11] == [f"kNN借用{s}" for s in range(10)]
    assert names[-1] == "欠損のある変数を除く" and F[-1][1] is complete_columns and len(F) == 12
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 3)), columns=list("abc"))
    X.iloc[[0, 3], 1] = np.nan
    outs = [f(X).iloc[[0, 3], 1].tolist() for _, f in F[1:11]]
    assert all(not np.isnan(v) for o in outs for v in o)
    assert F[1][1](X).equals(F[1][1](X))


def test_fills_pass_categorical_and_donor_count(monkeypatch):
    seen = []
    monkeypatch.setattr(V, "knn_hotdeck", lambda X, k, rng, cat: seen.append((k, cat)) or X)
    for _, f in V.fills(True)[1:3]:
        f(pd.DataFrame({"a": [1]}))
    assert seen == [(5, True), (5, True)]


def test_guarded_minimum_vars():
    X = pd.DataFrame(np.ones((3, 12)))
    assert V.guarded(complete_columns)(X).shape[1] == 12
    X.iloc[0, :3] = np.nan
    with pytest.raises(ValueError):
        V.guarded(complete_columns)(X)
    X2 = pd.DataFrame(np.ones((3, 10)))
    assert V.guarded(complete_columns)(X2).shape[1] == 10
    f = lambda X: X
    assert V.guarded(f) is f


def test_summarize_flags_split():
    rows = []
    for d, ranks in [("C", (50, [50] * 10, 50)), ("A", (1, [1] * 9 + [9], 2)), ("B", (1, [9] * 10, 1))]:
        r0, rk, rc = ranks
        rows.append((d, "LOF", "元の方法", r0, 100))
        rows += [(d, "LOF", f"kNN借用{s}", r, 100) for s, r in enumerate(rk)]
        rows.append((d, "LOF", "欠損のある変数を除く", rc, 100))
    R = pd.DataFrame(rows, columns=["データ", "方法", "補い方", "順位", "単位の数"])
    S = V.summarize(R).set_index("データ")
    assert S.loc["A", "kNN順位の中央値"] == 1 and S.loc["A", "kNN最大"] == 9 and S.loc["A", "kNN最小"] == 1
    assert not S.loc["A", "p<0.05が分かれる"]
    assert S.loc["B", "p<0.05が分かれる"] and S.loc["B", "kNN順位の中央値"] == 9
    assert not S.loc["C", "p<0.05が分かれる"] and S.loc["C", "変数を除いた順位"] == 50
    assert list(S.index) == ["C", "A", "B"]
    assert list(V.summarize(R).columns) == ["データ", "方法", "単位の数", "元の順位", "kNN順位の中央値", "kNN最小", "kNN最大",
                                            "変数を除いた順位", "p<0.05が分かれる"]
    assert S.loc["A", "元の順位"] == 1 and S.loc["A", "単位の数"] == 100 and S.loc["A", "方法"] == "LOF"


def test_summarize_border_and_missing_complete():
    rows = [("A", "SD", "元の方法", 4, 100), ("A", "SD", "kNN借用0", 5, 100)]
    R = pd.DataFrame(rows, columns=["データ", "方法", "補い方", "順位", "単位の数"])
    S = V.summarize(R).iloc[0]
    assert S["p<0.05が分かれる"] and np.isnan(S["変数を除いた順位"])
