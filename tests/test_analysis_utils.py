import numpy as np
import pandas as pd
import pytest

from scripts.analysis_utils import (complete_matrix, knn_weights, lingam_prior, loo_residual_scores, moran, parallel_k, rank_p, robust_edges,
                                    scale_scores, within_group_perm)


def test_complete_matrix_filters_rows_cols_and_duplicates():
    B = pd.DataFrame({"a": [1.0, 2, 3, 4, 5], "b": [2.0, 4, 6, 8, 10], "c": [5.0, 1, 4, 2, 3],
                      "d": [1.0, np.nan, 2, 3, 4], "e": [7.0, 7, 7, 7, 7], "f": [np.nan] * 5},
                     index=["A", "B", "C", "D", "X"])
    Z = complete_matrix(B, ["A", "B", "C", "D"])
    # X は対象外、B は d が欠損なので d は落ちる、e は分散0、f は全て欠損、b は a と相関1なので落ちる
    assert list(Z.index) == ["A", "B", "C", "D"]
    assert list(Z.columns) == ["a", "c"]
    assert Z.mean().abs().max() < 1e-12 and np.allclose(Z.std(), 1)


def test_complete_matrix_row_threshold_and_rmax():
    B = pd.DataFrame({"a": [1.0, 2, 3, np.nan], "b": [1.0, 3, 2, np.nan], "c": [3.0, 1, 4, 5]}, index=list("PQRS"))
    # S は値が1/3しかないので min_row=0.5 で除かれ、a・b・c が全て残る
    Z = complete_matrix(B, list("PQRS"))
    assert list(Z.index) == list("PQR") and list(Z.columns) == ["a", "b", "c"]
    # P・Q・Rでの相関: a-b 0.5、a-c 約0.33、b-c 約-0.65。r_max=0.4 では b だけ落ちる
    Z2 = complete_matrix(B, list("PQRS"), r_max=0.4)
    assert list(Z2.columns) == ["a", "c"]
    # 相関がちょうど r_max の b は残り(> で判定)、b と0.65の c が落ちる
    Z3 = complete_matrix(B, list("PQRS"), r_max=0.5)
    assert list(Z3.columns) == ["a", "b"]
    # min_row を上げると S 以外も判定が変わらないことと、S を含めると全指標に欠損が出て c だけ残ることの確認
    Z4 = complete_matrix(B, list("PQRS"), min_row=0.3)
    assert list(Z4.index) == list("PQRS") and list(Z4.columns) == ["c"]


def test_parallel_k_detects_two_factors():
    rng = np.random.default_rng(1)
    n = 400
    f = rng.standard_normal((n, 2))
    X = np.column_stack([f[:, 0]] * 4 + [f[:, 1]] * 4) + 0.3 * rng.standard_normal((n, 8))
    Z = pd.DataFrame(X)
    k, kraw = parallel_k(Z, np.random.default_rng(0))
    assert kraw == 2 and k == 2
    k1, kraw1 = parallel_k(Z, np.random.default_rng(0), kmin=3)
    assert (k1, kraw1) == (3, 2)
    k2, _ = parallel_k(Z, np.random.default_rng(0), kmax=1, kmin=1)
    assert k2 == 1


def test_parallel_k_noise_and_all_factors():
    rng = np.random.default_rng(2)
    Z = pd.DataFrame(rng.standard_normal((300, 6)))
    _, kraw = parallel_k(Z, np.random.default_rng(0))
    assert kraw == 0
    # 全ての固有値が乱数を超えることはないが、乱数の数を1回にしても動くことの確認
    _, kraw2 = parallel_k(Z, np.random.default_rng(0), nsim=1)
    assert kraw2 <= 1


def test_scale_scores_assignment_sign_and_threshold():
    Z = pd.DataFrame({"x1": [1.0, -1, 0], "x2": [2.0, 0, -2], "y1": [0.0, 1, -1], "z": [5.0, 5, 5]})
    load = pd.DataFrame({"F1": [0.9, -0.8, 0.1, 0.3], "F2": [0.1, 0.2, 0.7, 0.35]}, index=["x1", "x2", "y1", "z"])
    S, n = scale_scores(Z, load)
    # x1(+)と x2(−)が F1、y1 が F2。z は F2 が最大だが0.35<0.4で使わない
    assert n == {"F1": 2, "F2": 1}
    assert S["F1"].tolist() == [(1 - 2) / 2, (-1 + 0) / 2, (0 + 2) / 2]
    assert S["F2"].tolist() == [0.0, 1.0, -1.0]
    S2, n2 = scale_scores(Z, load, thr=0.35)
    assert n2 == {"F1": 2, "F2": 2}
    S3, n3 = scale_scores(Z, load, thr=0.95)
    assert n3 == {} and S3.shape == (3, 0)


def test_lingam_prior():
    cols = ["geo:F1", "wdi:F1", "geo:F2", "fao:F1"]
    pk = lingam_prior(cols)
    assert pk.dtype.kind == "i"
    assert pk[0].tolist() == [-1, 0, -1, 0]
    assert pk[2].tolist() == [-1, 0, -1, 0]
    assert (pk[1] == -1).all() and (pk[3] == -1).all()
    assert (lingam_prior(cols, exog_prefix="fao:")[3] == [0, 0, 0, -1]).all()


def test_robust_edges():
    cols = ["a", "b", "c"]
    P = np.zeros((2, 3, 3))
    P[:, 1, 0] = [0.9, 0.85]   # a→b
    P[:, 2, 1] = [0.4, 0.55]   # b→c(片方の種だけ0.5以上)
    P[:, 0, 2] = [0.3, 0.2]    # c→a(どの種も0.5未満)
    B = np.array([[0, 0, 0], [0.7, 0, 0], [0, -0.2, 0]])
    e = robust_edges(P, cols, B)
    assert e[["cause", "effect"]].values.tolist() == [["a", "b"], ["b", "c"]]
    assert e.p_min.tolist() == [0.85, 0.4] and e.p_max.tolist() == [0.9, 0.55]
    assert e.coef.tolist() == [0.7, -0.2]
    assert len(robust_edges(P, cols, B, show=0.95)) == 0
    assert len(robust_edges(P, cols, B, show=0.55)) == 2


def test_knn_weights_and_moran():
    lat = [0, 0, 0, 0, 60]
    lon = [0, 1, 3, 10, 0]
    W = knn_weights(lat, lon, k=2)
    assert np.allclose(W.sum(1), 1) and np.all(np.diag(W) == 0)
    assert W[0].tolist() == [0, 0.5, 0.5, 0, 0]
    assert W[3, 2] == 0.5
    # 経度180度をまたいでも近い点を隣とする(大円距離)
    W2 = knn_weights([0, 0, 0], [179, -179, 90], k=1)
    assert W2[0, 1] == 1 and W2[1, 0] == 1
    # 隣どうしが同じ値なら正、交互なら負
    W3 = knn_weights([0] * 6, [0, 1, 2, 30, 31, 32], k=2)
    assert moran([1, 1, 1, -1, -1, -1], W3) > 0.9
    e = np.array([1.0, 2, 3, 4, 5, 6])
    assert moran(e, W3) == pytest.approx(len(e) / W3.sum() * ((e - e.mean()) @ W3 @ (e - e.mean())) / ((e - e.mean()) @ (e - e.mean())))
    W4 = np.array([[0, 1], [1, 0]], float)
    assert moran([1, -1], W4) == pytest.approx(-1.0)
    assert moran([3, 1], W4) == pytest.approx(-1.0)


def test_within_group_perm():
    rng = np.random.default_rng(0)
    groups = [np.array([0, 2, 4]), np.array([1, 3]), np.array([5])]
    for _ in range(20):
        p = within_group_perm(groups, 6, rng)
        assert sorted(p[[0, 2, 4]].tolist()) == [0, 2, 4]
        assert sorted(p[[1, 3]].tolist()) == [1, 3]
        assert p[5] == 5
    seen = {tuple(within_group_perm(groups, 6, rng)) for _ in range(200)}
    assert len(seen) == 12
    assert within_group_perm([], 3, rng).tolist() == [0, 1, 2]


def test_complete_matrix_edge_cases():
    # 指標のちょうど半分に値がある国は残す(>=)
    B = pd.DataFrame({"a": [1.0, 2, 3, np.nan], "b": [2.0, 1, 3, 4]}, index=list("PQRS"))
    Z = complete_matrix(B, list("PQRS"))
    assert list(Z.index) == list("PQRS") and list(Z.columns) == ["b"]
    # 分散0の列が先頭にあっても除く
    C = pd.DataFrame({"k": [1.0, 1, 1, 1], "x": [1.0, 2, 4, 3], "y": [4.0, 1, 2, 3]}, index=list("PQRS"))
    Zc = complete_matrix(C, list("PQRS"))
    assert list(Zc.columns) == ["x", "y"] and Zc.notna().all().all()


def test_robust_edges_index_reset():
    P = np.zeros((1, 3, 3))
    P[0, 1, 0] = 0.6
    P[0, 2, 1] = 0.9
    e = robust_edges(P, ["a", "b", "c"], np.zeros((3, 3)))
    # 作る順(a→b, b→c)と確率の順が逆なので、並べ替えた後に行番号を振り直しているかが分かる
    assert e.index.tolist() == [0, 1] and e.cause.tolist() == ["b", "a"]


def test_knn_weights_duplicate_locations():
    # 同じ位置の点があると cos の和が丸めで1を超えうる。clip しないと距離が NaN になり隣が正しく選ばれない
    # この座標では同じ2点の cos の和が 1.0000000000000002 になる
    lat = [-3.201932190746845, -3.201932190746845, -33.86, 51.5]
    lon = [-96.34574892985061, -96.34574892985061, 151.2, -0.12]
    W = knn_weights(lat, lon, k=1)
    assert W[0, 1] == 1 and W[1, 0] == 1
    assert not np.isnan(W).any()


def test_defaults_kmax_and_k():
    rng = np.random.default_rng(3)
    n = 500
    f = rng.standard_normal((n, 8))
    X = np.repeat(f, 3, axis=1) + 0.3 * rng.standard_normal((n, 24))
    k, kraw = parallel_k(pd.DataFrame(X), np.random.default_rng(0))
    assert kraw == 8 and k == 6
    W = knn_weights(np.linspace(-60, 60, 12), np.linspace(-170, 170, 12))
    assert ((W > 0).sum(1) == 5).all()


def test_loo_residual_scores_identity_fit():
    # B=0 なら誤差は中心化した値そのもの。国Aを除くと残りは [2,4] と [0,0]
    F = pd.DataFrame({"x": [10.0, 2, 4], "y": [1.0, 0, 0]}, index=["A", "B", "C"])
    sc = loo_residual_scores(F, lambda X: np.zeros((2, 2)))
    # A: 平均(3,0)、SD(1,0)→ y のSDが0なので inf。x の z=7
    assert np.isinf(sc["A"])
    # B: 学習データ [10,1],[4,0] 平均(7,0.5) SD(3,0.5) → z=(-5/3, -1)
    assert sc["B"] == pytest.approx(np.sqrt(((5 / 3) ** 2 + 1) / 2))


def test_loo_residual_scores_uses_B_and_finds_outlier():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.uniform(-1, 1, n)
    y = 2 * x + 0.1 * rng.uniform(-1, 1, n)
    y[5] = 2 * x[5] + 1.0   # 因果の式からだけ外れる国(値の範囲は普通)
    F = pd.DataFrame({"x": x, "y": y})
    B = np.array([[0, 0], [2.0, 0]])
    sc = loo_residual_scores(F, lambda X: B)
    assert sc.idxmax() == 5
    # B を使わないと y の値自体は普通なので5番は目立たない
    sc0 = loo_residual_scores(F, lambda X: np.zeros((2, 2)))
    assert sc0.rank(ascending=False)[5] > 3
    # fit には除いた国を含まない中心化済みのデータが渡る
    seen = []
    loo_residual_scores(F.iloc[:3], lambda X: seen.append(X.copy()) or np.zeros((2, 2)))
    assert [s.shape for s in seen] == [(2, 2)] * 3
    assert np.allclose(seen[0].mean(0), 0) and np.allclose(seen[0][:, 0], F.x.iloc[1:3] - F.x.iloc[1:3].mean())


def test_rank_p():
    s = pd.Series({"A": 3.0, "B": 1.0, "J": 2.0, "C": 2.0})
    assert rank_p(s, "J") == (3, 0.75)
    assert rank_p(s, "A") == (1, 0.25)


def test_combined_rank_p():
    from scripts.analysis_utils import combined_rank_p
    S = pd.DataFrame({"m1": [5.0, 4, 3, 2, 1], "m2": [1.0, 5, 4, 3, 2]}, index=list("ABCDE"))
    # 順位/5: A (0.2, 1.0) B (0.4, 0.2) C (0.6, 0.4) D (0.8, 0.6) E (1.0, 0.8)
    k, p, s = combined_rank_p(S, "B")
    assert s.round(6).tolist() == [0.6, 0.3, 0.5, 0.7, 0.9]
    assert (k, p) == (1, 0.2)
    k, p, s = combined_rank_p(S, "A", how="min")
    assert s.round(6).tolist() == [0.2, 0.2, 0.4, 0.6, 0.8]
    assert (k, p) == (2, 0.4)
    # 同順位は小さい方の順位(より外れた側)に揃える
    T = pd.DataFrame({"m": [2.0, 2, 1]}, index=list("XYZ"))
    k, p, s = combined_rank_p(T, "Y")
    assert np.allclose(s, [1 / 3, 1 / 3, 1.0]) and k == 2


def _plane_data(seed=0, n=40, d=6):
    rng = np.random.default_rng(seed)
    T = rng.normal(size=(n, 2)) * [3.0, 2.0]
    X = np.c_[T, np.zeros((n, d - 2))] + rng.normal(scale=0.05, size=(n, d))
    return X


def test_loo_pca_distances_separates_on_plane_and_off_plane():
    from scripts.analysis_utils import loo_pca_distances
    X = _plane_data()
    X[0] = [15.0, 0, 0, 0, 0, 0]      # 平面の上で遠い
    X[1] = [0.0, 0, 4, 0, 0, 0]       # 平面から外れる
    Z = pd.DataFrame(X, index=[f"c{i}" for i in range(len(X))])
    sd, od = loo_pca_distances(Z, 2)
    assert sd.idxmax() == "c0" and od.idxmax() == "c1"
    assert od["c0"] < 0.5 and sd["c1"] < 2
    assert list(sd.index) == list(Z.index)


def test_loo_pca_distances_matches_direct_formula():
    from sklearn.decomposition import PCA
    from scripts.analysis_utils import loo_pca_distances
    rng = np.random.default_rng(1)
    Z = pd.DataFrame(rng.normal(size=(12, 5)) + 3.0)
    sd, od = loo_pca_distances(Z, 2)
    tr = Z.drop(index=4).values
    mu = tr.mean(axis=0)
    p = PCA(2).fit(tr - mu)
    x = Z.values[4] - mu
    t = p.transform(x[None])[0]
    assert np.isclose(sd[4], np.sqrt((t ** 2 / p.explained_variance_).sum()))
    assert np.isclose(od[4], np.linalg.norm(x - p.inverse_transform(t[None])[0]))
    # 全成分を使えば残差は0、K を増やすと直交距離は増えない
    _, od_full = loo_pca_distances(Z, 5)
    assert od_full.abs().max() < 1e-8
    _, od3 = loo_pca_distances(Z, 3)
    assert (od3 <= od + 1e-12).all()


def test_lof_scores_isolated_point_is_max():
    from scripts.analysis_utils import lof_scores
    X = _plane_data(2)
    X[5] = [20.0, 20, 0, 0, 0, 0]
    Z = pd.DataFrame(X, index=[f"c{i}" for i in range(len(X))])
    s = lof_scores(Z, 5)
    assert s.idxmax() == "c5" and s["c5"] > 2
    assert s.drop("c5").median() < 1.5


def test_setting_ranks_rows_and_ranks():
    from scripts.analysis_utils import setting_ranks
    X = _plane_data(3)
    X[0] = [0.0, 0, 5, 0, 0, 0]
    Z = pd.DataFrame(X, index=[f"c{i}" for i in range(len(X))])
    T = setting_ranks(Z, "c0", [2, 3], [4])
    assert list(T["設定"]) == ["K=2", "K=2", "K=3", "K=3", "k=4"]
    assert list(T["方法"]) == ["PCA 主成分空間での距離", "PCA 直交距離"] * 2 + ["LOF"]
    od2 = T[(T["方法"] == "PCA 直交距離") & (T["設定"] == "K=2")].iloc[0]
    assert od2["順位"] == 1 and od2["国の数"] == len(Z) and np.isclose(od2["p"], 1 / len(Z))
    assert T[T["方法"] == "LOF"].iloc[0]["順位"] == 1
    # 平面から外れた点は、2成分の主成分空間では中心に近い
    sd2 = T[(T["方法"] == "PCA 主成分空間での距離") & (T["設定"] == "K=2")].iloc[0]
    assert sd2["順位"] > len(Z) // 2


def test_loo_kpca_error_flags_off_manifold_point_and_matches_direct():
    from sklearn.decomposition import KernelPCA
    from scripts.analysis_utils import loo_kpca_error
    X = _plane_data(4, n=30)
    X[0] = [0.0, 0, 15, 0, 0, 0]
    Z = pd.DataFrame(X, index=[f"c{i}" for i in range(len(X))])
    e = loo_kpca_error(Z, 2)
    assert e.idxmax() == "c0" and list(e.index) == list(Z.index)
    tr = np.delete(X, 3, axis=0)
    D = ((tr[:, None] - tr[None]) ** 2).sum(-1)
    g = 1 / np.median(D[np.triu_indices(len(tr), 1)])
    kp = KernelPCA(n_components=2, kernel="rbf", gamma=g, fit_inverse_transform=True).fit(tr)
    assert np.isclose(e["c3"], np.linalg.norm(X[3] - kp.inverse_transform(kp.transform(X[3][None]))[0]))


def test_categorical_matrix_filters_fills_mode_and_one_hot():
    from scripts.analysis_utils import categorical_matrix
    M = pd.DataFrame({"a": ["x", "x", "y", np.nan, "x", "y", "x", "x", "y", "x"],
                      "b": ["p", np.nan, np.nan, "q", "p", "p", "q", "p", "p", "q"],
                      "c": ["u", "v", "u", "v", "u", "v", "u", "v", "u", "w"]}, index=list("ABCDEFGHIJ"))
    C, X = categorical_matrix(M)
    # a は記録率90%で残り、欠損は最頻値 x で補う。b は80%で落ちる
    assert list(C.columns) == ["a", "c"] and C.loc["D", "a"] == "x"
    assert list(X.columns) == ["a=x", "a=y", "c=u", "c=v", "c=w"]
    assert (X.sum(axis=1) == 2).all() and X.loc["J", "c=w"] == 1
    # 指示変数のユークリッド距離の2乗 = 食い違う変数の数の2倍
    d2 = ((X.loc["A"] - X.loc["C"]) ** 2).sum()
    assert d2 == 2 * (C.loc["A"] != C.loc["C"]).sum()
    C2, _ = categorical_matrix(M, min_cov=0.8)
    assert list(C2.columns) == ["a", "b", "c"]


def test_mean_mismatch_and_plain_rarity():
    from scripts.analysis_utils import mean_mismatch, plain_rarity
    C = pd.DataFrame({"a": ["x", "x", "x", "y"], "b": ["p", "q", "p", "p"]}, index=list("ABCD"))
    m = mean_mismatch(C)
    # A: aで食い違う相手1/3、bで1/3 → 1/3。D: aで3/3、bで1/3 → 2/3
    assert np.isclose(m["A"], 1 / 3) and np.isclose(m["D"], 2 / 3) and np.isclose(m["B"], (1 / 3 + 1) / 2)
    r = plain_rarity(C)
    assert np.isclose(r["A"], (-np.log(3 / 4) - np.log(3 / 4)) / 2)
    assert np.isclose(r["D"], (-np.log(1 / 4) - np.log(3 / 4)) / 2)
    assert r.idxmax() in ("B", "D") and np.isclose(r["B"], r["D"])


def test_missing_distance_numeric_uses_common_columns():
    from scripts.analysis_utils import missing_distance
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, np.nan], "b": [0.0, 2.0, np.nan, np.nan]})
    D = missing_distance(X)
    za = (X.a - X.a.mean()) / X.a.std()
    zb = (X.b - X.b.mean()) / X.b.std()
    assert np.isclose(D[0, 1], ((za[0] - za[1]) ** 2 + (zb[0] - zb[1]) ** 2) / 2)
    assert np.isclose(D[0, 2], (za[0] - za[2]) ** 2)
    assert np.isinf(D[0, 3]) and np.isinf(D[3, 3])
    assert np.allclose(D[:3, :3], D[:3, :3].T) and np.allclose(np.diag(D)[:3], 0)


def test_missing_distance_categorical_is_mismatch_share():
    from scripts.analysis_utils import missing_distance
    X = pd.DataFrame({"a": ["x", "x", "y"], "b": ["p", "q", np.nan], "c": ["s", "s", "s"]})
    D = missing_distance(X, categorical=True)
    assert np.isclose(D[0, 1], 1 / 3) and np.isclose(D[0, 2], 1 / 2) and np.isclose(D[1, 2], 1 / 2)
    assert np.allclose(np.diag(D), 0)


def test_knn_hotdeck_copies_from_nearest_donors():
    from scripts.analysis_utils import knn_hotdeck
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 3))
    X = pd.DataFrame(np.c_[base, base[:, 0] * 10 + 100], columns=list("abcd"))
    X.loc[0, "a":"c"] = base[1] + 1e-3
    X.loc[0, "d"] = np.nan
    X.loc[1, "d"] = 7.0
    for s in range(5):
        Y = knn_hotdeck(X, 1, np.random.default_rng(s))
        assert Y.loc[0, "d"] == 7.0 and Y.notna().all().all()
        assert Y.drop(index=0).equals(X.drop(index=0))
    vals = {knn_hotdeck(X, 3, np.random.default_rng(s)).loc[0, "d"] for s in range(30)}
    d = ((X.drop(columns="d") - X.drop(columns="d").mean()) / X.drop(columns="d").std())
    near = (d - d.loc[0]).pow(2).sum(axis=1).drop(0).sort_values().index[:3]
    assert vals == set(X.loc[near, "d"])


def test_knn_hotdeck_categorical_and_dtype():
    from scripts.analysis_utils import knn_hotdeck
    X = pd.DataFrame({"a": ["x", "x", "y", "y", "y"], "b": ["p", "p", "q", "q", "q"],
                      "c": [np.nan, "u", "v", "v", "v"]})
    for s in range(5):
        Y = knn_hotdeck(X, 1, np.random.default_rng(s), categorical=True)
        assert Y.loc[0, "c"] == "u"
    Xn = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    Yn = knn_hotdeck(Xn, 1, np.random.default_rng(0))
    assert Yn.dtypes.eq(float).all() and Yn.loc[2, "a"] in (2.0, 4.0)
    Xs = Xn.set_axis(list("pqrs"))
    assert list(knn_hotdeck(Xs, 1, np.random.default_rng(0)).index) == list("pqrs")


def test_complete_columns_and_fill_hooks():
    from scripts.analysis_utils import categorical_matrix, complete_columns
    X = pd.DataFrame({"a": [1, 2, np.nan], "b": [1, 2, 3]})
    assert list(complete_columns(X).columns) == ["b"]
    M = pd.DataFrame({"v": ["a"] * 9 + [np.nan], "w": list("ababababab")})
    C, _ = categorical_matrix(M, fill=lambda Y: Y.fillna("z"))
    assert C.loc[9, "v"] == "z"
    C, _ = categorical_matrix(M, fill=complete_columns)
    assert list(C.columns) == ["w"]


def test_loo_pca_distances_deterministic_on_wide_data():
    from scripts.analysis_utils import loo_pca_distances
    Z = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 600)))
    a, b = loo_pca_distances(Z, 5), loo_pca_distances(Z, 5)
    assert np.array_equal(a[0].values, b[0].values) and np.array_equal(a[1].values, b[1].values)


def test_loo_mahalanobis_matches_direct_and_flags_outlier():
    from scripts.analysis_utils import loo_mahalanobis
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)) @ np.array([[1, 0.8, 0], [0, 1, 0.5], [0, 0, 1]])
    X[0] = [1.5, -1.5, 1.5]
    Z = pd.DataFrame(X, index=[f"c{i}" for i in range(40)])
    m = loo_mahalanobis(Z)
    assert list(m.index) == list(Z.index) and m.idxmax() == "c0"
    o = np.delete(X, 5, axis=0)
    d = X[5] - o.mean(axis=0)
    assert np.isclose(m["c5"], np.sqrt(d @ np.linalg.inv(np.cov(o, rowvar=False)) @ d))
    Zs = Z * [1, 10, 100]
    assert np.allclose(loo_mahalanobis(Zs).values, m.values)


def test_save_unit_scores(tmp_path):
    from scripts.analysis_utils import save_unit_scores
    save_unit_scores("D", "m", pd.Series({"a": 1.5}), root=tmp_path / "u")
    t = pd.read_csv(tmp_path / "u/D__m.csv", index_col=0)
    assert list(t.columns) == ["score"] and t.loc["a", "score"] == 1.5


def test_lof_matches_sklearn_without_ties():
    from sklearn.neighbors import LocalOutlierFactor
    from scripts.analysis_utils import lof_scores
    Z = pd.DataFrame(np.random.default_rng(3).normal(size=(40, 4)))
    ref = -LocalOutlierFactor(n_neighbors=5).fit(Z.values).negative_outlier_factor_
    assert np.allclose(lof_scores(Z, 5).values, ref, rtol=1e-9)


def test_lof_ties_all_included_and_order_free():
    # 原点から距離1の点が4つあり、k=2 では同点の4つ全てが近傍になる。a の近傍も同点の o・b・d の3つ
    from scripts.analysis_utils import lof_scores
    Z = pd.DataFrame([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [5, 5], [5, 6]], dtype=float,
                     index=list("oabcdxy"))
    s = lof_scores(Z, 2)
    p = lof_scores(Z.iloc[::-1], 2)
    assert np.allclose(s.values, p.reindex(s.index).values)
    kd = np.sqrt(2)  # a〜d の2番目の距離
    lrd_a = 1 / ((1 + 2 * kd) / 3 + 1e-10)
    lrd_o = 1 / (kd + 1e-10)
    assert np.isclose(s["o"], lrd_a / lrd_o)
    assert s["x"] > s["o"]


def test_at_least_and_rank_desc_treat_tiny_differences_as_ties():
    from scripts.analysis_utils import at_least, rank_desc, rank_p
    s = pd.Series({"a": 2.0, "b": 2.0 + 1e-15, "c": 1.0, "d": 2.0 - 1e-6, "e": 1e9 * (1 - 1e-10)})
    assert at_least(s, 2.0 + 1e-15).tolist() == [True, True, False, False, True]
    assert rank_desc(s).tolist() == [3, 3, 5, 4, 1]
    assert rank_p(s, "a") == (3, 3 / 5) and rank_p(s, "e") == (1, 1 / 5)
    big = pd.Series({"x": 1e9, "y": 1e9 * (1 - 5e-10), "z": 1e9 * (1 - 2e-9)})
    assert rank_p(big, "x") == (2, 2 / 3)


def test_at_least_tolerance_floor_for_small_values_and_rank_index():
    from scripts.analysis_utils import at_least, rank_desc
    assert at_least(pd.Series([1 - 1.5e-9, 1 - 0.5e-9]), 1.0).tolist() == [False, True]
    assert list(rank_desc(pd.Series({"p": 1.0, "q": 0.0})).index) == ["p", "q"]


def test_od_contrib_sums_to_squared_od():
    from scripts.analysis_utils import loo_pca_distances, od_contrib
    rng = np.random.default_rng(5)
    Z = pd.DataFrame(rng.normal(size=(30, 6)), index=[f"c{i}" for i in range(30)], columns=list("abcdef"))
    c = od_contrib(Z, "c3", 2)
    _, od = loo_pca_distances(Z, 2)
    assert list(c.index) == list("abcdef") and (c >= 0).all()
    assert np.isclose(c.sum(), od["c3"] ** 2)
    Z.loc["c3", "e"] += 50  # 1つの指標だけを大きくずらすと、その指標の寄与が最大になる
    assert od_contrib(Z, "c3", 2).idxmax() == "e"
