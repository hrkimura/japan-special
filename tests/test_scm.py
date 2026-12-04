from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.scm import (ascm_cv_lambda, ascm_predict, ascm_weights, rmspe, scale_predictors, scm, sdid, simplex_qp,
                         synth_v, synth_w_given_v)

ADH = Path(__file__).resolve().parents[1] / "data/adh2015/repgermany_updated.dta"


def test_simplex_qp_recovers_convex_combination():
    rng = np.random.default_rng(1)
    X0 = rng.normal(size=(30, 8))
    w_true = np.array([0.5, 0.3, 0.2, 0, 0, 0, 0, 0])
    w = simplex_qp(X0 @ w_true, X0)
    assert np.allclose(w, w_true, atol=1e-4)
    assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12


def test_simplex_qp_outside_hull_picks_nearest_vertex():
    X0 = np.array([[0.0, 1.0], [0.0, 1.0]])
    w = simplex_qp(np.array([5.0, 5.0]), X0)
    assert np.allclose(w, [0, 1], atol=1e-6)


def test_simplex_qp_respects_v():
    # 1行目だけを重視すれば1行目を合わせる単位が選ばれる
    X0 = np.array([[1.0, 0.0], [0.0, 1.0]])
    x1 = np.array([1.0, 1.0])
    assert simplex_qp(x1, X0, v=[1.0, 1e-6])[0] > 0.99
    assert simplex_qp(x1, X0, v=[1e-6, 1.0])[1] > 0.99


def test_scale_predictors_uses_sd_over_all_units():
    x1 = np.array([1.0, 10.0])
    X0 = np.array([[2.0, 3.0], [20.0, 30.0]])
    x1s, X0s = scale_predictors(x1, X0)
    sd = np.array([1.0, 10.0])
    assert np.allclose(x1s, x1 / sd) and np.allclose(X0s, X0 / sd[:, None])


def _factor_panel(seed=0, T0=25, T1=10, J=15, effect=-0.5, shift=0.0):
    rng = np.random.default_rng(seed)
    T = T0 + T1
    f = np.cumsum(rng.normal(size=(T, 2)), axis=0)
    load = rng.uniform(0, 1, size=(2, J))
    Y0 = f @ load + rng.normal(scale=0.01, size=(T, J))
    w_true = np.zeros(J)
    w_true[:3] = [0.5, 0.3, 0.2]
    y1 = Y0 @ w_true + shift
    y1[T0:] += effect
    return y1, Y0, T0, w_true


def test_scm_recovers_effect_inside_hull():
    y1, Y0, T0, _ = _factor_panel()
    w, c = scm(y1[:T0], Y0[:T0])
    gap = y1[T0:] - (c + Y0[T0:] @ w)
    assert np.allclose(gap, -0.5, atol=0.05)


def test_demeaned_scm_handles_level_shift_plain_scm_does_not():
    y1, Y0, T0, _ = _factor_panel(shift=3.0)
    w, c = scm(y1[:T0], Y0[:T0], demean=True)
    gap = y1[T0:] - (c + Y0[T0:] @ w)
    assert np.allclose(gap, -0.5, atol=0.05)
    w2, c2 = scm(y1[:T0], Y0[:T0])
    assert c2 == 0.0
    assert rmspe(y1[:T0] - Y0[:T0] @ w2) > 0.5


def test_sdid_recovers_effect_with_unit_fixed_effect():
    y1, Y0, T0, _ = _factor_panel(shift=3.0, seed=3)
    tau, omega, lam = sdid(y1[:T0], Y0[:T0], y1[T0:], Y0[T0:])
    assert np.allclose(tau, -0.5, atol=0.1)
    assert abs(omega.sum() - 1) < 1e-9 and abs(lam.sum() - 1) < 1e-9


def test_sdid_did_special_case_parallel_trends():
    # 全単位が同じ時間効果+単位固定効果なら、どのウェイトでも DiD は真の効果を返す
    rng = np.random.default_rng(4)
    T0, T1, J = 10, 5, 6
    t = np.cumsum(rng.normal(size=T0 + T1))
    Y0 = t[:, None] + rng.normal(size=J)
    y1 = t + 2.0
    y1[T0:] += 0.7
    tau, _, _ = sdid(y1[:T0], Y0[:T0], y1[T0:], Y0[T0:])
    assert np.allclose(tau, 0.7, atol=1e-6)


def test_ascm_beats_scm_outside_hull():
    # 処置国の因子負荷が全ドナーの範囲外にあると SCM は外れ、リッジ補正で改善する
    rng = np.random.default_rng(5)
    T0, T1, J = 30, 10, 20
    f = np.cumsum(rng.normal(size=(T0 + T1, 2)), axis=0)
    load = rng.uniform(0, 1, size=(2, J))
    Y0 = f @ load + rng.normal(scale=0.01, size=(T0 + T1, J))
    y1 = f @ np.array([1.5, 1.5])
    lam = ascm_cv_lambda(y1[:T0], Y0[:T0])
    pred, _ = ascm_predict(y1[:T0], Y0[:T0], Y0[T0:], lam)
    w, _ = scm(y1[:T0], Y0[:T0])
    err_scm = rmspe(y1[T0:] - Y0[T0:] @ w)
    err_ascm = rmspe(y1[T0:] - pred)
    assert err_ascm < 0.5 * err_scm


def test_ascm_with_huge_lambda_equals_scm():
    y1, Y0, T0, _ = _factor_panel()
    pred, w = ascm_predict(y1[:T0], Y0[:T0], Y0[T0:], 1e12)
    assert np.allclose(pred, Y0[T0:] @ w, atol=1e-6)


def _adh_matrices(d, pred_years, special, z_years):
    units = sorted(d["index"].unique())
    rows = []
    for u in units:
        s = d[d["index"] == u].set_index("year")
        r = [s.loc[pred_years, v].mean() for v in ("gdp", "trade", "infrate")]
        r += [s.loc[yrs, v].mean() for v, yrs in special]
        rows.append(r)
    X = np.array(rows).T
    Z = np.array([d[d["index"] == u].set_index("year").loc[z_years, "gdp"].values for u in units]).T
    i = units.index(7.0)
    don = [k for k in range(len(units)) if k != i]
    names = [d[d["index"] == units[k]]["country"].iloc[0] for k in don]
    return X[:, i], X[:, don], Z[:, i], Z[:, don], names


@pytest.mark.skipif(not ADH.exists(), reason="ADH の再現データがない")
def test_reproduces_adh2015_table1():
    d = pd.read_stata(ADH)
    # rep_updated.r と同じ指定: 1971-80 の予測変数・1981-90 の GDP で V を選び、1981-90 の予測変数で W を解く
    x1, X0, z1, Z0, _ = _adh_matrices(
        d, list(range(1971, 1981)),
        [("industry", list(range(1971, 1981))), ("schooling", [1970, 1975]), ("invest70", [1980])],
        list(range(1981, 1991)))
    v = synth_v(x1, X0, z1, Z0)
    x1, X0, _, _, names = _adh_matrices(
        d, list(range(1981, 1991)),
        [("industry", list(range(1981, 1991))), ("schooling", [1980, 1985]), ("invest80", [1980])],
        list(range(1960, 1990)))
    w = dict(zip(names, synth_w_given_v(x1, X0, v)))
    expected = {"Austria": 0.42, "USA": 0.22, "Japan": 0.16, "Switzerland": 0.11, "Netherlands": 0.09}
    for name, val in w.items():
        assert abs(val - expected.get(name, 0.0)) <= 0.05, (name, val, w)


def test_ascm_weights_sum_to_one_and_improve_pre_fit():
    rng = np.random.default_rng(6)
    T0, J = 30, 20
    f = np.cumsum(rng.normal(size=(T0, 2)), axis=0)
    Y0 = f @ rng.uniform(0, 1, size=(2, J))
    y1 = f @ np.array([1.5, 1.5])
    g = ascm_weights(y1, Y0, 1.0)
    w, _ = scm(y1, Y0)
    assert abs(g.sum() - 1) < 1e-9
    assert g.min() < 0
    assert rmspe(y1 - Y0 @ g) < rmspe(y1 - Y0 @ w)


PROP99 = Path(__file__).resolve().parents[1] / "data/prop99/california_prop99.csv"


def test_ascm_matches_independent_ridge_formula():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(7)
    T0, T1, J = 15, 6, 10
    Y0 = np.cumsum(rng.normal(size=(T0 + T1, J)), axis=0)
    y1 = 2.0 * Y0[:, 0] - 0.5 * Y0[:, 1]
    lam = 3.0
    pred, _ = ascm_predict(y1[:T0], Y0[:T0], Y0[T0:], lam)
    w, _ = scm(y1[:T0], Y0[:T0])
    m = Ridge(alpha=lam).fit(Y0[:T0].T, Y0[T0:].T)
    expected = Y0[T0:] @ w + m.predict(y1[:T0][None])[0] - m.predict(Y0[:T0].T).T @ w
    assert np.allclose(pred, expected, atol=1e-6)


def test_simplex_ls_intercept_recovers_weights_with_offset():
    from scripts.scm import _simplex_ls_intercept
    rng = np.random.default_rng(8)
    A = rng.normal(size=(40, 6)) + rng.normal(size=6) * 5
    w_true = np.array([0.6, 0.4, 0, 0, 0, 0])
    w = _simplex_ls_intercept(7.0 + A @ w_true, A)
    assert np.allclose(w, w_true, atol=1e-4)


def test_ascm_cv_picks_lambda_with_smallest_holdout_error():
    rng = np.random.default_rng(9)
    T0, J = 30, 15
    base = np.cumsum(rng.normal(size=(T0, 2)), axis=0) @ rng.uniform(0, 1, size=(2, J))
    Y0 = base + rng.normal(scale=0.5, size=(T0, J))
    y1 = Y0[:, :2] @ np.array([0.5, 0.5]) + rng.normal(scale=0.5, size=T0)
    grid = np.array([1e-8, 1.0, 1e3, 1e12])

    def holdout(lam):
        return sum((y1[t] - ascm_predict(y1[:t], Y0[:t], Y0[t:t + 1], lam)[0][0]) ** 2 for t in range(T0 - 5, T0))
    errs = np.array([holdout(lam) for lam in grid])
    order = np.argsort(-errs)  # 最良を末尾に置き、先頭を返すだけの実装では通らないようにする
    assert errs.max() > 1.01 * errs.min()
    assert ascm_cv_lambda(y1, Y0, grid=grid[order]) == grid[order][-1]


@pytest.mark.skipif(not PROP99.exists(), reason="Prop 99 のデータがない")
def test_reproduces_arkhangelsky2021_table1():
    d = pd.read_csv(PROP99, sep=";")
    Y = d.pivot(index="Year", columns="State", values="PacksPerCapita")
    y1 = Y.pop("California").to_numpy()
    Y0 = Y.to_numpy()
    T0 = int((Y.index < 1989).sum())
    tau, _, _ = sdid(y1[:T0], Y0[:T0], y1[T0:], Y0[T0:])
    assert abs(tau.mean() - (-15.6)) <= 0.1
    w, _ = scm(y1[:T0], Y0[:T0])
    assert abs((y1[T0:] - Y0[T0:] @ w).mean() - (-19.6)) <= 0.1
    w, c = scm(y1[:T0], Y0[:T0], demean=True)
    assert abs((y1[T0:] - c - Y0[T0:] @ w).mean() - (-11.1)) <= 0.1
