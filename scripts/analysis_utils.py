import numpy as np
import pandas as pd


def complete_matrix(B, countries, min_row=0.5, r_max=0.99):
    """国×指標の表から、指定した国のうち指標の min_row 以上に値がある国を選び、その全ての国に値があって分散が0でない指標だけを残す。
    相関の絶対値が r_max を超える指標は、先に出てきた1つだけ残す。列ごとに標準化して返す。"""
    B = B[B.index.isin(countries)]
    B = B[B.notna().mean(axis=1) >= min_row]
    B = B.loc[:, B.notna().all()]
    B = B.loc[:, B.std() > 0]
    R = B.corr().abs().values
    keep = []
    for i in range(R.shape[0]):
        if all(R[i, j] <= r_max for j in keep):
            keep.append(i)
    B = B.iloc[:, keep]
    return (B - B.mean()) / B.std()


def parallel_k(Z, rng, nsim=100, kmin=2, kmax=6):
    """平行分析: 固有値が乱数データの95パーセンタイル以下になる最初の位置を因子数とする。(上下限で切った数, 切る前の数)を返す。"""
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Z.values.T)))[::-1]
    sims = [np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(Z.shape).T)))[::-1] for _ in range(nsim)]
    below = ev <= np.percentile(sims, 95, axis=0)
    k = int(np.argmax(below)) if below.any() else len(ev)
    return min(kmax, max(kmin, k)), k


def scale_scores(Z, load, thr=0.4):
    """各指標を負荷量の絶対値が最大の因子に割り当て、絶対値が thr 以上の指標の符号をそろえた単純平均を、その因子の尺度得点とする。
    varimaxの因子得点はほぼ無相関になり因果探索で辺が出ようがないので、相関の残る尺度得点を使う。"""
    best = load.abs().idxmax(axis=1)
    S, n = {}, {}
    for c in load.columns:
        items = [i for i in Z.columns if best[i] == c and abs(load.loc[i, c]) >= thr]
        if items:
            S[c] = (Z[items] * np.sign(load.loc[items, c])).mean(axis=1)
            n[c] = len(items)
    return pd.DataFrame(S, index=Z.index), n


def lingam_prior(cols, exog_prefix="geo:"):
    """DirectLiNGAMの事前知識の行列。exog_prefix で始まる変数には、そうでない変数から矢印が入らない(0)、他は不明(-1)。"""
    pk = -np.ones((len(cols), len(cols)), dtype=int)
    for i, a in enumerate(cols):
        if a.startswith(exog_prefix):
            for j, b in enumerate(cols):
                if not b.startswith(exog_prefix):
                    pk[i, j] = 0
    return pk


def robust_edges(P, cols, B, show=0.5):
    """P: 種ごとの出現確率(種×結果×原因)。どれかの種で show 以上の辺を、種の最小・最大と全データでの係数 B[結果, 原因] とともに返す。"""
    lo, hi = P.min(0), P.max(0)
    rows = [(cols[j], cols[i], lo[i, j], hi[i, j], B[i, j])
            for i in range(len(cols)) for j in range(len(cols)) if hi[i, j] >= show]
    return pd.DataFrame(rows, columns=["cause", "effect", "p_min", "p_max", "coef"]).sort_values("p_min", ascending=False, ignore_index=True)


def knn_weights(lat_deg, lon_deg, k=5):
    """大円距離で近い k 点を隣とする行標準化した重み行列。"""
    lat, lon = np.radians(np.asarray(lat_deg, float)), np.radians(np.asarray(lon_deg, float))
    D = np.arccos(np.clip(np.sin(lat)[:, None] * np.sin(lat) + np.cos(lat)[:, None] * np.cos(lat) * np.cos(lon[:, None] - lon), -1, 1))
    np.fill_diagonal(D, np.inf)
    W = np.zeros_like(D)
    for i, row in enumerate(np.argsort(D, axis=1)[:, :k]):
        W[i, row] = 1 / k
    return W


def moran(e, W):
    e = np.asarray(e, float) - np.mean(e)
    return len(e) / W.sum() * (e @ W @ e) / (e @ e)


def within_group_perm(groups, n, rng):
    """groups(添字の配列のリスト)の中だけで添字を並べ替えた置換を返す。"""
    perm = np.arange(n)
    for idx in groups:
        perm[idx] = rng.permutation(idx)
    return perm


def loo_residual_scores(F, fit):
    """各国(行)を除いたデータで fit(中心化した配列)→ 隣接行列 B を推定し、除いた国の外生的な誤差 (I−B)(x−平均) を
    学習データの誤差の列ごとのSDで割った値の二乗平均の平方根を返す。"""
    X = F.values
    p = X.shape[1]
    sc = {}
    for k, c in enumerate(F.index):
        tr = np.delete(X, k, axis=0)
        mu = tr.mean(axis=0)
        I = np.eye(p) - fit(tr - mu)
        z = (I @ (X[k] - mu)) / ((tr - mu) @ I.T).std(axis=0)
        sc[c] = np.sqrt((z ** 2).mean())
    return pd.Series(sc)


TIE_TOL = 1e-9


def at_least(s, x):
    """s の各値が x 以上か。固有値の数値解などの誤差で同じ値がずれるので、相対 TIE_TOL 以内の差は同点とみなす。"""
    return s >= x - TIE_TOL * max(1.0, abs(x))


def rank_desc(s):
    """各単位について、それと同じかより大きい値を持つ単位の数(同点は at_least と同じ扱い)。"""
    v = s.values
    return pd.Series([int(at_least(v, x).sum()) for x in v], index=s.index)


def rank_p(s, target):
    """target 以上の値を持つ国の数とその割合(片側の順位p値)。"""
    k = int(at_least(s, s[target]).sum())
    return k, k / len(s)


def combined_rank_p(S, target, how="mean"):
    """S: 国×方法のスコア(大きいほど外れ)。各方法の順位(1=最大、同順位は小さい方)を国の数で割り、
    方法についての平均(how="mean")か最小(how="min")を国ごとの統計量とする。target 以下の国の数とその割合を返す。"""
    R = S.rank(ascending=False, method="min") / len(S)
    s = R.mean(axis=1) if how == "mean" else R.min(axis=1)
    k = int((s <= s[target]).sum())
    return k, k / len(S), s


def loo_pca_distances(Z, K):
    """各国(行)を除いたデータでK成分のPCAを当て、除いた国の主成分空間での距離(得点を固有値で割った二乗和の平方根)と
    直交距離(再構成の残差のノルム)を返す。"""
    from sklearn.decomposition import PCA
    X = Z.values
    sd, od = {}, {}
    for i, c in enumerate(Z.index):
        tr = np.delete(X, i, axis=0)
        mu = tr.mean(axis=0)
        p = PCA(n_components=K, svd_solver="full").fit(tr - mu)
        x = X[i] - mu
        t = p.components_ @ x
        sd[c] = np.sqrt((t ** 2 / p.explained_variance_).sum())
        od[c] = np.linalg.norm(x - t @ p.components_)
    return pd.Series(sd), pd.Series(od)


def lof_scores(Z, k):
    """LOF(大きいほど外れ)。sklearn は k 番目と同じ距離の点を任意に1つだけ選び、0/1 のデータでは結果が
    計算の方式やスレッド数で変わるので、Breunig et al. (2000) の定義どおり同点を全て近傍に含める。
    同点がなければ sklearn と同じ値(lrd の分母の 1e-10 も sklearn に合わせた)。"""
    from scipy.spatial.distance import cdist
    D = cdist(Z.values.astype(float), Z.values.astype(float))
    np.fill_diagonal(D, np.inf)
    kd = np.sort(D, axis=1)[:, k - 1]
    N = D <= kd[:, None]
    reach = np.maximum(D, kd[None, :])
    lrd = 1 / (np.where(N, reach, 0).sum(1) / N.sum(1) + 1e-10)
    return pd.Series((N * lrd[None, :]).sum(1) / N.sum(1) / lrd, index=Z.index)


def setting_ranks(Z, target, Ks, ks):
    """PCA の成分数 Ks と LOF の近傍数 ks を変えたときの、target の順位(target 以上の国の数)と p の表。"""
    out = []
    for K in Ks:
        sd, od = loo_pca_distances(Z, K)
        for name, s in [("PCA 主成分空間での距離", sd), ("PCA 直交距離", od)]:
            r, p = rank_p(s, target)
            out.append((name, f"K={K}", r, len(s), p))
    for k in ks:
        r, p = rank_p(lof_scores(Z, k), target)
        out.append(("LOF", f"k={k}", r, len(Z), p))
    return pd.DataFrame(out, columns=["方法", "設定", "順位", "国の数", "p"])


def loo_kpca_error(Z, K, kernel="rbf"):
    """各国(行)を除いたデータでK成分のRBFカーネルPCAを当て、除いた国の再構成誤差を返す。
    gamma は学習データの国どうしの距離の二乗の中央値の逆数。"""
    from sklearn.decomposition import KernelPCA
    X = Z.values
    Dall = np.array([((X - x) ** 2).sum(-1) for x in X])
    iu = np.triu_indices(len(X) - 1, 1)
    out = {}
    for i, c in enumerate(Z.index):
        tr = np.delete(X, i, axis=0)
        D = np.delete(np.delete(Dall, i, axis=0), i, axis=1)
        g = 1 / np.median(D[iu])
        kp = KernelPCA(n_components=K, kernel=kernel, gamma=g, fit_inverse_transform=True, random_state=0).fit(tr)
        out[c] = np.linalg.norm(X[i] - kp.inverse_transform(kp.transform(X[i][None]))[0])
    return pd.Series(out)


def categorical_matrix(M, min_cov=0.9, fill=None):
    """M: 単位×変数のカテゴリの値(欠損はNaN)。記録率 min_cov 以上の変数だけを残し、欠損を補う
    (fill を省くと変数ごとの最頻値)。返り値: 補った値の表と、値ごとの0/1の指示変数(標準化しない)。"""
    M = M.loc[:, M.notna().mean() >= min_cov]
    C = fill(M) if fill else M.apply(lambda s: s.fillna(s.mode().iloc[0]))
    X = pd.get_dummies(C.astype(str), prefix_sep="=").astype(float)
    return C, X


def mean_mismatch(C):
    """各単位について、他の全ての単位と値が食い違う変数の割合の平均(変数について平均)。"""
    n = len(C)
    cnt = C.apply(lambda s: s.map(s.value_counts()))
    return ((n - cnt) / (n - 1)).mean(axis=1)


def plain_rarity(C):
    """重み付けなしの値の珍しさ: 自分と同じ値を持つ単位の割合の −log を変数について平均。"""
    cnt = C.apply(lambda s: s.map(s.value_counts()))
    return (-np.log(cnt / len(C))).mean(axis=1)


def missing_distance(X, categorical=False):
    """単位×変数(欠損はNaN)の単位どうしの距離を、両方に値のある変数だけで測る。
    数値は標準化した値の差の2乗の平均、カテゴリは値が食い違う変数の割合。共通の変数がなければ inf。"""
    O = X.notna().values.astype(float)
    common = O @ O.T
    if categorical:
        H = pd.get_dummies(X.astype(object), prefix_sep="=").values.astype(float)
        diff = common - H @ H.T
    else:
        Z = ((X - X.mean()) / X.std()).fillna(0).values
        Z2 = Z ** 2
        diff = Z2 @ O.T + O @ Z2.T - 2 * Z @ Z.T
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.where(common > 0, diff / common, np.inf)
    return np.maximum(D, 0)


def knn_hotdeck(X, k, rng, categorical=False):
    """欠損した各値に、その変数に値のある単位のうち距離が近い k 単位から1つをランダムに選んで、その値を入れる。"""
    D = missing_distance(X, categorical)
    V = X.values.copy()
    miss = X.isna().values
    for i, j in zip(*np.nonzero(miss)):
        donors = np.nonzero(~miss[:, j])[0]
        near = donors[np.argsort(D[i, donors], kind="stable")[:k]]
        V[i, j] = X.values[rng.choice(near), j]
    return pd.DataFrame(V, index=X.index, columns=X.columns).astype(X.dtypes.to_dict())


def complete_columns(X):
    """欠損のない変数だけを残す。"""
    return X.loc[:, X.notna().all()]


def loo_mahalanobis(Z):
    """各単位(行)を除いた単位の平均と共分散行列で測った、除いた単位のマハラノビス距離。"""
    X = Z.values
    out = {}
    for i, c in enumerate(Z.index):
        o = np.delete(X, i, axis=0)
        d = X[i] - o.mean(axis=0)
        out[c] = float(np.sqrt(d @ np.linalg.inv(np.cov(o.T)) @ d))
    return pd.Series(out)


def save_unit_scores(data, method, s, root="results/unit_scores"):
    """全単位のスコア(大きいほど外れている)を root/{data}__{method}.csv に書き出す。"""
    import os
    os.makedirs(root, exist_ok=True)
    s.rename("score").to_csv(f"{root}/{data}__{method}.csv")


def block_scores(Z, owner, blocks):
    """各ブロック(owner が同じ列の集まり)の第1主成分の得点を標準化したもの。"""
    from sklearn.decomposition import PCA
    F = pd.DataFrame(index=Z.index)
    for name in blocks:
        cols = owner.index[owner == name]
        F[name] = PCA(n_components=1).fit_transform(Z[cols].values)[:, 0]
    return (F - F.mean()) / F.std()


def od_contrib(Z, target, K):
    """target を除いたデータでK成分のPCAを当て、target の再構成の残差の2乗を指標ごとに返す(合計は直交距離の2乗)。"""
    from sklearn.decomposition import PCA
    tr = Z.drop(index=target).values
    mu = tr.mean(axis=0)
    p = PCA(n_components=K, svd_solver="full").fit(tr - mu)
    x = Z.loc[target].values - mu
    r = x - (p.components_ @ x) @ p.components_
    return pd.Series(r ** 2, index=Z.columns)
