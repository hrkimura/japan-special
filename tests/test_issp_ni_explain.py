import sys
from pathlib import Path
import math

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.issp_ni_explain import (fit_quality, good_not_very_proud, loo_fit, outside_range, loo_residual, mahal_rank, ridge_loo, wdi_means,
                                      within_spearman)


def test_wdi_means_skips_missing_and_filters():
    W = pd.DataFrame({"Country Code": ["A", "A", "B"], "Indicator Code": ["x", "y", "x"],
                      "2011": [1.0, 5.0, np.nan], "2012": [3.0, 7.0, 4.0], "2013": [9.0, 9.0, 9.0]})
    M = wdi_means(W, ["x"], ["2011", "2012"])
    assert list(M.columns) == ["x"]
    assert math.isclose(M.loc["A", "x"], 2.0) and math.isclose(M.loc["B", "x"], 4.0)


def test_loo_residual_excludes_key():
    X = pd.DataFrame({"g": [0.0, 1.0, 2.0, 3.0, 4.0, 2.0]}, index=list("abcdeK"))
    y = pd.Series([1.0, 3.2, 4.8, 7.1, 8.9, 30.0], index=X.index)
    r, sd, z = loo_residual(y, X, "K")
    b = np.polyfit(X["g"][:5], y[:5], 1)
    assert math.isclose(r, 30.0 - np.polyval(b, 2.0))
    res = y[:5] - np.polyval(b, X["g"][:5])
    assert math.isclose(sd, res.std(ddof=2))
    assert math.isclose(z, r / sd)


def test_within_spearman_per_group_dropna():
    d = pd.DataFrame({"V4": ["A"] * 4 + ["B"] * 4,
                      "p": [1, 2, 3, 4, 1, 2, 3, np.nan],
                      "q": [1, 2, 3, 4, 3, 2, 1, 9]})
    s = within_spearman(d, "p", "q")
    assert math.isclose(s["A"], 1.0) and math.isclose(s["B"], -1.0)


def test_good_not_very_proud():
    num = pd.DataFrame({"V4": ["A"] * 5 + ["B"],
                        "V20": [1, 2, 3, 2, np.nan, 2],
                        "V58": [2, 1, 2, 3, 2, 2],
                        "WEIGHT": [1.0, 1.0, 1.0, 2.0, 5.0, 1.0]})
    s = good_not_very_proud(num)
    assert math.isclose(s["A"], 60.0)   # 賛成かつ非「とても」: 1行目(1)と4行目(2) / 1+1+1+2
    assert math.isclose(s["B"], 100.0)


def test_within_spearman_is_rank_based():
    d = pd.DataFrame({"V4": ["A"] * 4, "p": [1, 2, 3, 4], "q": [1, 2, 3, 100]})
    assert math.isclose(within_spearman(d, "p", "q")["A"], 1.0)


def test_good_not_very_proud_ignores_other_missing():
    num = pd.DataFrame({"V4": ["A", "A"], "V20": [1, 4], "V58": [2, 2], "V25": [np.nan, 1], "WEIGHT": [1.0, 1.0]})
    assert math.isclose(good_not_very_proud(num)["A"], 50.0)


def test_ridge_loo_small_alpha_matches_ols():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(20, 2)), index=[f"u{i}" for i in range(20)], columns=["a", "b"])
    y = 3 + 2 * X["a"] - X["b"] + rng.normal(scale=0.1, size=20)
    y["u0"] += 5
    pred, r, s, z, a = ridge_loo(y, X, "u0", [1e-8])
    o = X.index[1:]
    A = np.column_stack([np.ones(19), X.loc[o]])
    b = np.linalg.lstsq(A, y[o], rcond=None)[0]
    assert math.isclose(pred, np.r_[1, X.loc["u0"]] @ b, rel_tol=1e-6)
    assert math.isclose(r, y["u0"] - pred) and math.isclose(z, r / s)
    # 一つ抜きの残差を直接計算したものと一致する
    cv = []
    for i in o:
        oo = o.drop(i)
        bb = np.linalg.lstsq(np.column_stack([np.ones(18), X.loc[oo]]), y[oo], rcond=None)[0]
        cv.append(y[i] - np.r_[1, X.loc[i]] @ bb)
    assert math.isclose(s, np.std(cv, ddof=1), rel_tol=1e-5)


def test_ridge_loo_picks_best_alpha():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(25, 8)), index=[f"u{i}" for i in range(25)])
    y = pd.Series(rng.normal(size=25), index=X.index)   # X と無関係 → 強い罰則が選ばれる
    assert ridge_loo(y, X, "u0", [1e-3, 1e4])[4] == 1e4
    y2 = 4 * X[0] + rng.normal(scale=0.01, size=25)      # 強く関係 → 弱い罰則
    assert ridge_loo(y2, X, "u0", [1e-3, 1e4])[4] == 1e-3


def test_mahal_rank():
    X = pd.DataFrame({"a": [0, 1, -1, 0, 0, 10.0], "b": [1, 0, 0, -1, 0, 0]}, index=list("abcdeK"))
    assert mahal_rank(X, "K") == (1, 6)
    Y = pd.DataFrame({"a": [1, -1, 0, 0, 0.0], "b": [0, 0, 1, -1, 0.0]}, index=list("abcde"))
    assert mahal_rank(Y, "e") == (5, 5)  # e は他の4点の平均にちょうど乗る


def _brute_ridge_cv(y, X, key, a):
    """ridge_loo と同じく、key を除いた全単位で一度だけ標準化し、一つずつ抜いてリッジを当てはめ直す。"""
    o = X.index.drop(key)
    mu, sd = X.loc[o].mean(), X.loc[o].std(ddof=0).replace(0, 1.0)
    Z = (X - mu) / sd
    cv = []
    for i in o:
        oo = o.drop(i)
        zm, ym = Z.loc[oo].mean(), y[oo].mean()
        Zc = (Z.loc[oo] - zm).to_numpy()
        b = np.linalg.solve(Zc.T @ Zc + a * np.eye(Zc.shape[1]), Zc.T @ (y[oo] - ym).to_numpy())
        cv.append(y[i] - (ym + (Z.loc[i] - zm).to_numpy() @ b))
    return np.std(cv, ddof=1)


def test_ridge_loo_cv_matches_brute_force_with_scaling_and_constant():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(15, 3)) * [1, 10, 100], index=[f"u{i}" for i in range(15)], columns=list("abc"))
    X["k"] = 7.0
    y = X["a"] + 0.1 * X["b"] + rng.normal(size=15)
    pred, r, s, z, a = ridge_loo(y, X, "u0", [5.0])
    assert math.isclose(s, _brute_ridge_cv(y, X, "u0", 5.0), rel_tol=1e-8)
    assert np.isfinite(pred)


def test_ridge_loo_huge_penalty_predicts_mean():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(12, 2)), index=[f"u{i}" for i in range(12)])
    y = pd.Series(rng.normal(size=12), index=X.index) + 4 * X[0]
    pred = ridge_loo(y, X, "u0", [1e9])[0]
    assert math.isclose(pred, y.iloc[1:].mean(), rel_tol=1e-6)


def test_mahal_rank_shift_invariant():
    Y = pd.DataFrame({"a": [1, -1, 0, 0, 0.0], "b": [0, 0, 1, -1, 0.0]}, index=list("abcde")) + [5, -3]
    assert mahal_rank(Y, "e") == (5, 5)
    Y.loc["a"] = [5, 40]
    assert mahal_rank(Y, "a")[0] == 1


def test_ridge_loo_prediction_matches_direct_fit():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(15, 3)), index=[f"u{i}" for i in range(15)])
    y = X[0] - X[1] + rng.normal(size=15)
    pred = ridge_loo(y, X, "u0", [3.0])[0]
    o = X.index[1:]
    mu, sd = X.loc[o].mean(), X.loc[o].std(ddof=0)
    Z = ((X.loc[o] - mu) / sd).to_numpy()
    b = np.linalg.solve(Z.T @ Z + 3.0 * np.eye(3), Z.T @ (y[o] - y[o].mean()).to_numpy())
    assert math.isclose(pred, y[o].mean() + (((X.loc["u0"] - mu) / sd).to_numpy() @ b), rel_tol=1e-9)


def test_ridge_loo_selects_min_squared_cv_error():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(20, 4)), index=[f"u{i}" for i in range(20)])
    y = X[0] + rng.normal(scale=1.0, size=20)
    alphas = [0.1, 3.0, 30.0, 300.0]
    chosen = ridge_loo(y, X, "u0", alphas)[4]
    # 直接計算した一つ抜きの二乗誤差の平均が最小の罰則と一致する
    def mse(a):
        o = X.index[1:]
        mu, sd = X.loc[o].mean(), X.loc[o].std(ddof=0)
        Z = (X - mu) / sd
        e = []
        for i in o:
            oo = o.drop(i)
            zm, ym = Z.loc[oo].mean(), y[oo].mean()
            Zc = (Z.loc[oo] - zm).to_numpy()
            b = np.linalg.solve(Zc.T @ Zc + a * np.eye(4), Zc.T @ (y[oo] - ym).to_numpy())
            e.append(y[i] - (ym + (Z.loc[i] - zm).to_numpy() @ b))
        return np.mean(np.square(e))
    assert chosen == min(alphas, key=mse)


def test_loo_fit_consistent_with_loo_residual():
    rng = np.random.default_rng(6)
    X = pd.DataFrame(rng.normal(size=(10, 2)), index=[f"u{i}" for i in range(10)])
    y = pd.Series(rng.normal(size=10), index=X.index) + 3 * X[0]
    y["u3"] += 10
    p = loo_fit(y, X, "u3")
    r, _, _ = loo_residual(y, X, "u3")
    assert math.isclose(y["u3"] - p["u3"], r)
    o = X.index.drop("u3")
    b = np.linalg.lstsq(np.column_stack([np.ones(9), X.loc[o]]), y[o], rcond=None)[0]
    assert np.allclose(p[o], np.column_stack([np.ones(9), X.loc[o]]) @ b)


def test_fit_quality():
    X = pd.DataFrame({"a": [0.0, 1, 2, 3, 4, 5]})
    y = pd.Series([0.0, 2, 4, 6, 8, 10])
    r2, cv = fit_quality(y, X)
    assert math.isclose(r2, 1.0) and math.isclose(cv, 1.0)
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(12, 3)))
    y = pd.Series(rng.normal(size=12))
    r2, cv = fit_quality(y, X)
    A = np.column_stack([np.ones(12), X])
    e = []
    for i in range(12):
        k = [j for j in range(12) if j != i]
        b = np.linalg.lstsq(A[k], y[k], rcond=None)[0]
        e.append(y[i] - A[i] @ b)
    ss = ((y - y.mean()) ** 2).sum()
    assert math.isclose(cv, 1 - np.square(e).sum() / ss)
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    assert math.isclose(r2, 1 - ((y - A @ b) ** 2).sum() / ss)
    assert cv < r2


def test_outside_range():
    X = pd.DataFrame({"a": [1.0, 2, 3, 5], "b": [1.0, 2, 3, 0], "c": [1.0, 2, 3, 2]}, index=list("xyzK"))
    assert outside_range(X, "K") == ["a", "b"]
    X.loc["K", "a"] = 3.0
    assert outside_range(X, "K") == ["b"]
