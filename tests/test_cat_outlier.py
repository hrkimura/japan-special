import numpy as np
import pandas as pd

from scripts.cat_outlier import run


def test_run_ranks_odd_unit_first():
    rng = np.random.default_rng(0)
    vals = rng.choice(["a", "b"], size=(40, 12), p=[0.9, 0.1])
    M = pd.DataFrame(vals, index=[f"u{i}" for i in range(40)], columns=[f"v{j}" for j in range(12)])
    M.iloc[0] = "c"
    M.iloc[5, 3] = np.nan
    R, C, mm = run(M, "u0")
    assert list(R["方法"]) == ["平均の不一致率", "PCA 主成分空間での距離", "PCA 直交距離", "カーネルPCA 再構成誤差", "LOF"]
    assert R.set_index("方法").loc["平均の不一致率", "順位"] == 1
    assert (R["単位の数"] == 40).all() and np.allclose(R["p"], R["順位"] / 40)
    assert C.isna().sum().sum() == 0 and mm.idxmax() == "u0"


def test_run_passes_component_number(monkeypatch):
    import scripts.cat_outlier as co
    seen = []
    def fake_pca(X, K):
        seen.append(("pca", K))
        s = pd.Series(range(len(X)), index=X.index, dtype=float)
        return s, s
    def fake_kpca(X, K):
        seen.append(("kpca", K))
        return pd.Series(range(len(X)), index=X.index, dtype=float)
    monkeypatch.setattr(co, "loo_pca_distances", fake_pca)
    monkeypatch.setattr(co, "loo_kpca_error", fake_kpca)
    M = pd.DataFrame(np.random.default_rng(1).choice(["a", "b"], size=(10, 4)), index=list("ABCDEFGHIJ"))
    co.run(M, "A")
    assert seen == [("pca", 5), ("kpca", 5)] and co.K == 5
