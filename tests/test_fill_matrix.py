import numpy as np
import pandas as pd

from scripts.fill_matrix import prep, run


def test_prep_drops_sparse_and_constant_columns_and_standardizes():
    X = pd.DataFrame({"a": [1.0, 2, 3, 4, np.nan, 6, 7, 8, 9, 10], "b": [np.nan] * 2 + list(np.arange(8.0)),
                      "c": [5.0] * 10, "d": np.arange(10.0)[::-1], "e": [0.0, 0.1] * 5})
    Z = prep(X)
    # a は欠損がちょうど10%で残り中央値で補完、b は欠損20%で落ち、c は分散0で落ち、分散の小さい e は残る
    assert list(Z.columns) == ["a", "d", "e"]
    assert Z.isna().sum().sum() == 0 and np.allclose(Z.std(), 1) and np.allclose(Z.mean(), 0)


def test_run_ranks_target_for_each_method():
    rng = np.random.default_rng(0)
    n = 30
    X = np.c_[rng.normal(size=(n, 2)) * 3, rng.normal(scale=0.05, size=(n, 6))]
    X[0, 4] = 8.0
    Z = pd.DataFrame(X, index=[f"c{i}" for i in range(n)])
    L = pd.DataFrame(rng.uniform(size=(n, 3)), index=Z.index, columns=list("xyz"))
    L["y"] = L["x"] * 2 + rng.uniform(size=n) * 0.1
    L.loc["c0", "y"] = L.loc["c0", "x"] * 2 + 5
    R = run(Z, "c0", ["SD", "OD", "KPCA", "LOF", "LiNGAM"], L)
    assert list(R["方法"]) == ["PCA 主成分空間での距離", "PCA 直交距離", "カーネルPCA 再構成誤差", "LOF", "LiNGAM 外生的な誤差"]
    r = dict(zip(R["方法"], R["順位"]))
    assert r["PCA 直交距離"] == 1 and r["LOF"] == 1 and r["LiNGAM 外生的な誤差"] == 1
    assert (R["国の数"] == n).all() and np.allclose(R["p"], R["順位"] / n)
    R2 = run(Z, "c0", ["KPCA"])
    assert list(R2["方法"]) == ["カーネルPCA 再構成誤差"]
    from scripts.analysis_utils import loo_kpca_error, rank_p
    assert R2["順位"].iloc[0] == rank_p(loo_kpca_error(Z, 5), "c0")[0]
    assert list(run(Z, "c0", ["OD"])["方法"]) == ["PCA 直交距離"]
    assert list(run(Z, "c0", ["SD"])["方法"]) == ["PCA 主成分空間での距離"]


def test_run_passes_component_number_to_kpca(monkeypatch):
    import scripts.fill_matrix as fm
    seen = []
    monkeypatch.setattr(fm, "loo_kpca_error", lambda Z, K: seen.append(K) or pd.Series(range(len(Z)), index=Z.index))
    Z = pd.DataFrame(np.random.default_rng(0).normal(size=(8, 3)), index=list("abcdefgh"))
    fm.run(Z, "a", ["KPCA"])
    assert seen == [fm.K] == [5]
