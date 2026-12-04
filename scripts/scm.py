"""合成コントロール法とその変種(SCM, demeaned SCM, Augmented SCM, Synthetic DiD)。

行列の向き: 処置前の結果は Y0pre (T0×J, ドナー), y1pre (T0,) のように、行が時点・列が単位。
"""
import numpy as np
from scipy.optimize import minimize


def _simplex_min(H, c):
    """min_w w'Hw - 2c'w  s.t. w >= 0, sum w = 1(H は半正定値なので凸で、初期値は1つでよい)。"""
    n = len(c)
    # 目的関数の尺度が予測変数の単位で桁違いに変わるので、SLSQPの許容誤差が効くよう正規化する
    s = max(np.abs(H).max(), 1e-300)
    H, c = H / s, c / s
    r = minimize(lambda w: w @ H @ w - 2 * c @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * H @ w - 2 * c,
                 bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                                    "jac": lambda w: np.ones(n)}],
                 method="SLSQP", options={"ftol": 1e-13, "maxiter": 1000})
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def simplex_qp(x1, X0, v=None):
    """min_w (x1 - X0 w)' diag(v) (x1 - X0 w)  s.t. w >= 0, sum w = 1。"""
    k, J = X0.shape
    v = np.ones(k) if v is None else np.asarray(v, float)
    H = X0.T @ (v[:, None] * X0)
    c = X0.T @ (v * x1)
    return _simplex_min(H, c)


def scale_predictors(x1, X0):
    """R の Synth と同じく、各予測変数を処置国とドナーを合わせた標準偏差(不偏)で割る。"""
    allx = np.column_stack([X0, x1])
    sd = allx.std(axis=1, ddof=1)
    return x1 / sd, X0 / sd[:, None]


def synth_v(x1, X0, z1, Z0, n_restarts=4, seed=0):
    """Synth の入れ子最適化: Z(処置前の結果)の二乗誤差が最小になる対角 V を探す。"""
    x1s, X0s = scale_predictors(x1, X0)
    k = len(x1)

    def weights(p):
        v = np.abs(p) / np.abs(p).sum()
        return v, simplex_qp(x1s, X0s, v)

    def loss(p):
        if not np.isfinite(p).all() or np.abs(p).sum() == 0:
            return np.inf
        _, w = weights(p)
        e = z1 - Z0 @ w
        return e @ e / len(z1)

    Xall = np.column_stack([np.ones(X0s.shape[1] + 1), np.column_stack([x1s, X0s]).T])
    Zall = np.column_stack([z1, Z0]).T
    beta = np.linalg.lstsq(Xall, Zall, rcond=None)[0][1:]
    sv = np.diag(beta @ beta.T)
    starts = [np.full(k, 1.0 / k), sv / sv.sum()]
    rng = np.random.default_rng(seed)
    starts += [rng.dirichlet(np.ones(k)) for _ in range(n_restarts)]
    best = None
    for p0 in starts:
        for method in ("Nelder-Mead", "BFGS"):
            opts = {"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-12} if method == "Nelder-Mead" else {}
            r = minimize(loss, p0, method=method, options=opts)
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
    v, _ = weights(best.x)
    return v


def synth_w_given_v(x1, X0, v):
    x1s, X0s = scale_predictors(x1, X0)
    return simplex_qp(x1s, X0s, v)


def scm(y1pre, Y0pre, demean=False):
    """処置前の結果の各年を合わせる SCM。demean=True なら処置前平均の差を定数項として許す(Ferman & Pinto)。

    戻り値 (w, c): 反事実は c + Y0 @ w。
    """
    if demean:
        m1, m0 = y1pre.mean(), Y0pre.mean(axis=0)
        w = simplex_qp(y1pre - m1, Y0pre - m0)
        return w, m1 - m0 @ w
    return simplex_qp(y1pre, Y0pre), 0.0


def ascm_weights(y1pre, Y0pre, lam):
    """Augmented SCM(リッジ、Ben-Michael et al. 2021)の暗黙のウェイト γ = w + Xc (Xc'Xc + λI)^{-1} (x1 - X'w)。

    X は J×T0(ドナー×処置前年)、Xc はその列を中心化したもの。Σγ = 1 だが負の値をとりうる(外挿)。
    反事実はどの年も Y0 @ γ になる。
    """
    w, _ = scm(y1pre, Y0pre)
    X = Y0pre.T
    Xc = X - X.mean(axis=0)
    T0 = X.shape[1]
    resid = y1pre - X.T @ w
    return w + Xc @ np.linalg.solve(Xc.T @ Xc + lam * np.eye(T0), resid)


def ascm_predict(y1pre, Y0pre, Y0post, lam):
    g = ascm_weights(y1pre, Y0pre, lam)
    return Y0post @ g, g


def ascm_cv_lambda(y1pre, Y0pre, grid=None, n_hold=5):
    """処置前の最後の n_hold 年を1年ずつ予測する時間方向の交差検証で λ を選ぶ。"""
    T0 = len(y1pre)
    if grid is None:
        s = np.linalg.svd(Y0pre.T - Y0pre.T.mean(axis=0), compute_uv=False)
        grid = (s.max() ** 2) * np.logspace(-6, 1, 30)
    errs = []
    for lam in grid:
        e = 0.0
        for t in range(T0 - n_hold, T0):
            pred, _ = ascm_predict(y1pre[:t], Y0pre[:t], Y0pre[t:t + 1], lam)
            e += (y1pre[t] - pred[0]) ** 2
        errs.append(e)
    return grid[int(np.argmin(errs))]


def _simplex_ls_intercept(target, A, zeta2=0.0):
    """min_{w0, w in simplex} ||w0 + A w - target||^2 + zeta2 ||w||^2。定数項は中心化で消す。"""
    Ac = A - A.mean(axis=0)
    tc = target - target.mean()
    H = Ac.T @ Ac + zeta2 * np.eye(A.shape[1])
    return _simplex_min(H, Ac.T @ tc)


def sdid(y1pre, Y0pre, y1post, Y0post):
    """Synthetic DiD(Arkhangelsky et al. 2021, 処置国1つ)。各処置後年の効果と単位・時点のウェイトを返す。"""
    T0, J = Y0pre.shape
    T1 = len(y1post)
    sigma = np.diff(Y0pre, axis=0).std(ddof=1)
    zeta2 = (T1 ** 0.5) * sigma ** 2 * T0  # ζ = (N_tr T_post)^{1/4} σ を ζ² T_pre の形で使う
    omega = _simplex_ls_intercept(y1pre, Y0pre, zeta2)
    lam = _simplex_ls_intercept(Y0post.mean(axis=0), Y0pre.T, (1e-6 * sigma) ** 2 * J)
    base1 = lam @ y1pre
    base0 = lam @ Y0pre @ omega
    tau_t = (y1post - base1) - (Y0post @ omega - base0)
    return tau_t, omega, lam


def rmspe(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2)))
