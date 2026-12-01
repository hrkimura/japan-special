import numpy as np
import pandas as pd

from scripts import cross_lingam_b as Z


def test_body_factor_one_score_oriented_to_obesity():
    rng = np.random.default_rng(0)
    g = rng.normal(size=200)
    B = pd.DataFrame({"obese_Men": g + 0.3 * rng.normal(size=200), "under_Men": -g + 0.3 * rng.normal(size=200),
                      "obese_Women": 5 + 2 * g + 0.6 * rng.normal(size=200), "under_Women": -g + 0.3 * rng.normal(size=200)})
    P = Z.body_factor(B)
    assert list(P.columns) == ["body:size"] and list(P.index) == list(B.index)
    assert np.corrcoef(P["body:size"], B["obese_Women"])[0, 1] > 0.9
    assert np.corrcoef(P["body:size"], B["under_Men"])[0, 1] < -0.9
    # 全ての変数の符号を反転しても、得点は肥満と正の相関になる
    assert np.corrcoef(Z.body_factor(-B)["body:size"], -B["obese_Women"])[0, 1] > 0.9


def test_assemble_inner_join_dropna_and_standardize():
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=list("abcd"))
    b = pd.DataFrame({"y": [5.0, np.nan, 1.0, 3.0]}, index=list("abce"))
    F = Z.assemble([a, b])
    assert list(F.index) == ["a", "c"] and list(F.columns) == ["x", "y"]
    assert np.allclose(F.mean(), 0) and np.allclose(F.std(), 1)


def test_body_factor_exact_scale_free_and_index():
    from sklearn.decomposition import FactorAnalysis
    rng = np.random.default_rng(1)
    g = rng.normal(size=50)
    B = pd.DataFrame({"obese_Men": g + 0.5 * rng.normal(size=50), "under_Men": -g + 0.5 * rng.normal(size=50),
                      "obese_Women": g + 0.5 * rng.normal(size=50), "under_Women": -g + 0.5 * rng.normal(size=50)},
                     index=[f"c{i}" for i in range(50)])
    P = Z.body_factor(B)
    assert list(P.index) == list(B.index)
    S = (B - B.mean()) / B.std()
    fa = FactorAnalysis(n_components=1).fit(S.values)
    ref = fa.transform(S.values)[:, 0] * np.sign(fa.components_[0][2])
    assert np.allclose(P["body:size"].values, ref)
    assert np.allclose(Z.body_factor(B.assign(obese_Men=B["obese_Men"] * 100))["body:size"], P["body:size"])
