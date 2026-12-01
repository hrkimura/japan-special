import numpy as np
import pandas as pd
import pytest

from scripts.core import (count_extremes, country_level_test, exemplar_set, gst_matrix, gst_pair, is_scale_free,
                          one_sided_rank_p, script_of, two_sided_rank_p)


@pytest.mark.parametrize("name,expected", [
    ("GDP (current US$)", False),
    ("GDP per capita (current US$)", True),
    ("GDP per person employed (constant 2021 PPP $)", True),
    ("GNI (constant 2021 PPP $)", False),
    ("Land area (sq. km)", False),
    ("Population density (people per sq. km of land area)", True),
    ("Population, total", False),
    ("Gini index", True),
    ("Pupil-teacher ratio, primary", True),
    ("Total reserves in months of imports", True),
    ("Life expectancy at birth, total (years)", True),
    ("Consumer price index (2010 = 100)", False),
    ("GDP deflator (base year varies by country)", False),
    ("Inflation, GDP deflator (annual %)", True),
    ("Some index (base year varies by country)", False),
    ("Official exchange rate (LCU per US$, period average)", False),
    ("Unemployment, total (% of total labor force) (modeled ILO estimate)", True),
])
def test_is_scale_free(name, expected):
    assert is_scale_free(name) is expected


def test_count_extremes_unique_and_ties():
    W = pd.DataFrame({"A": [3, 1, 5, 2], "B": [1, 1, 4, np.nan], "C": [2, 0, 4, 3]}, index=list("wxyz"))
    rec, tail = count_extremes(W, 0.34)
    # w: A最大・B最小 / x: 最大はAとBの同点で0.5ずつ、C最小 / y: A最大、最小はBとCの同点で0.5ずつ / z: C最大・A最小
    assert rec.to_dict() == pytest.approx({"A": 3.5 / 4, "B": 2 / 3, "C": 2.5 / 4})
    # k = 0.34*n: n=3ならk=1.02(1位のみ)、n=2(z)ならk=0.68(誰も入らない)。
    # 同順位はmethod="max"で後ろの順位になるので、xの最大(A=B)とyの最小(B=C)は端に入らない
    assert tail.to_dict() == pytest.approx({"A": 2 / 4, "B": 1 / 3, "C": 1 / 4})


def test_count_extremes_skips_empty_row():
    W = pd.DataFrame({"A": [np.nan, 1.0], "B": [np.nan, 2.0]})
    rec, _ = count_extremes(W, 0.5)
    assert rec.to_dict() == {"A": 1.0, "B": 1.0}


def test_two_sided_rank_p():
    s = pd.Series({"a": 10, "b": 9, "c": 8, "d": 7, "e": np.nan})
    assert two_sided_rank_p(s, "a") == pytest.approx(0.5)
    assert two_sided_rank_p(s, "d") == pytest.approx(0.5)
    assert two_sided_rank_p(s, "b") == pytest.approx(1.0)
    t = pd.Series(range(20), index=[f"c{i}" for i in range(20)])
    assert two_sided_rank_p(t, "c19") == pytest.approx(0.1)


def test_gst_pair_known_values():
    assert gst_pair([1, 0], [0, 1]) == pytest.approx(1.0)
    assert gst_pair([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    # H_S=(0.18+0.5)/2=0.34, 平均(0.7,0.3)でH_T=0.42 → 0.08/0.42
    assert gst_pair([0.9, 0.1], [0.5, 0.5]) == pytest.approx(0.08 / 0.42)
    assert gst_pair([1, 0], [1, 0]) == 0.0


def test_gst_matrix_matches_pair():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4), size=5)
    P[4] = P[3]
    tab = pd.DataFrame(P, index=list("abcde"))
    G = gst_matrix(tab)
    for i in tab.index:
        for j in tab.index:
            assert G.loc[i, j] == pytest.approx(gst_pair(tab.loc[i], tab.loc[j]))
    one = pd.DataFrame([[1.0, 0.0], [1.0, 0.0]], index=["x", "y"])
    assert (gst_matrix(one).values == 0).all()


def test_count_extremes_tail_boundary_and_tie_method():
    W = pd.DataFrame({"A": [4], "B": [3], "C": [2], "D": [1]})
    _, tail = count_extremes(W, 0.25)
    # k=1ちょうど: 1位と最下位は入る(<=)
    assert tail.to_dict() == {"A": 1.0, "B": 0.0, "C": 0.0, "D": 1.0}
    T = pd.DataFrame({"A": [5], "B": [5], "C": [5], "D": [1], "E": [0], "F": [-1], "G": [-2], "H": [-3], "I": [-4], "J": [-5]})
    _, tail = count_extremes(T, 0.2)
    # 上位3国が同値: method="max"なら順位3 > k=2で入らない(平均順位2なら入ってしまう)。下側も同じ扱い
    assert tail[["A", "B", "C"]].tolist() == [0.0, 0.0, 0.0]
    assert tail[["I", "J"]].tolist() == [1.0, 1.0]
    U = pd.DataFrame({"A": [1], "B": [-5], "C": [-5], "D": [-5], "E": [9], "F": [8], "G": [7], "H": [6], "I": [5], "J": [4]})
    _, tail = count_extremes(U, 0.2)
    assert tail[["B", "C", "D"]].tolist() == [0.0, 0.0, 0.0]


def test_two_sided_rank_p_caps_and_ties():
    s = pd.Series({"a": 3, "b": 2, "c": 1})
    assert two_sided_rank_p(s, "b") == 1.0
    t = pd.Series({"a": 5, "b": 5, "c": 5, "d": 1, "e": 0, "f": -1})
    assert two_sided_rank_p(t, "a") == pytest.approx(1.0)
    u = pd.Series({"a": 9, "b": 8, "c": 7, "d": 6, "e": 5, "f": 4, "g": 3, "h": 2, "x": 1, "y": 1})
    assert two_sided_rank_p(u, "x") == pytest.approx(0.4)


def test_one_sided_rank_p():
    s = pd.Series({"a": 5.0, "b": 3.0, "c": 3.0, "d": 1.0, "e": np.nan})
    assert one_sided_rank_p(s, "a", True) == (1, 4, 0.25)
    assert one_sided_rank_p(s, "b", True) == (3, 4, 0.75)
    assert one_sided_rank_p(s, "b", False) == (3, 4, 0.75)
    assert one_sided_rank_p(s, "d", False) == (1, 4, 0.25)
    assert one_sided_rank_p(s, "a", False) == (4, 4, 1.0)


def test_country_level_test():
    rng = np.random.default_rng(0)
    cols = ["JPN", "A", "B", "C", "D"]
    W = pd.DataFrame(rng.normal(size=(6, 5)), columns=cols)
    W.loc[:, "JPN"] = 100.0
    W.loc[5, "JPN"] = np.nan
    W.loc[0, ["A", "B", "C"]] = np.nan
    W.loc[1, "D"] = np.nan
    used, out = country_level_test(W, "JPN", tail_frac=0.2, min_n=4, keep_frac=0.7)
    assert list(used.index) == [1, 2, 3, 4]
    rank, n, p, s = out["record"]
    assert (rank, n, p) == (1, 5, 0.2)
    assert s.index[0] == "JPN" and s["JPN"] == 1.0
    used2, out2 = country_level_test(W, "JPN", tail_frac=0.2, min_n=4, keep_frac=1.0)
    assert "D" not in out2["record"][3].index
    assert out2["record"][1] == 4


def test_country_level_test_ties_rank():
    W = pd.DataFrame({"JPN": [1.0, 0.0], "A": [1.0, 5.0], "B": [3.0, 2.0]})
    _, out = country_level_test(W, "JPN", min_n=3, keep_frac=0.5)
    rank, n, p, _ = out["record"]
    # 行0: 最大B、最小はJPNとAの同点で0.5ずつ。行1: 最大A、最小JPN。JPN・Aとも0.75で同順位、Bは0.5
    assert (rank, n, p) == (1, 3, 2 / 3)


def test_exemplar_set_parsing():
    assert exemplar_set("[a b c]") == {"a", "b", "c"}
    assert exemplar_set("[a-d]") == {"a", "b", "c", "d"}
    assert exemplar_set("[ぁァあア]") == {"ぁ", "ァ", "あ", "ア"}
    assert exemplar_set("[a {ch} b]") == {"a", "ch", "b"}
    bs = chr(92)
    assert exemplar_set("[" + bs + "u0041 " + bs + "- b]") == {"A", "-", "b"}
    assert exemplar_set("[" + bs + "u3042" + bs + "u3044 {ab}{cd}]") == {"あ", "い", "ab", "cd"}
    assert exemplar_set("[a" + bs + "-c]") == {"a", "-", "c"}
    assert exemplar_set("[" + bs + "u0061-" + bs + "u0063]") == {"a", "b", "c"}
    assert exemplar_set("[a - b]") == {"a", "b"} | set(chr(x) for x in range(ord("a"), ord("b") + 1))
    assert exemplar_set("[- a]") == {"-", "a"}
    assert exemplar_set("[a -]") == {"a", "-"}
    assert exemplar_set("[x-z w]") == {"x", "y", "z", "w"}


def test_script_of():
    assert script_of("漢") == "HAN"
    assert script_of("々") == "HAN"
    assert script_of("ー") is None
    assert script_of("あ") == "HIRAGANA"
    assert script_of("ア") == "KATAKANA"
    assert script_of("a") == "LATIN"
    assert script_of("́") is None
    assert script_of("ʰ") is None
    assert script_of("한") == "HANGUL"
    assert script_of("·") is None
    assert script_of(chr(0x200D)) is None
    assert script_of("ー") is None


def test_country_level_test_defaults_and_tail():
    cs = ["JPN"] + [f"C{i:03d}" for i in range(119)]
    rng = np.random.default_rng(5)
    W = pd.DataFrame(rng.normal(size=(3, 120)), columns=cs)
    W.loc[:, "JPN"] = 50.0
    W.loc[[0, 2], "C001"] = 49.0
    W.loc[[0, 2], "C050"] = 48.0
    W.loc[1, "C050"] = 0.0
    W.loc[2, cs[100:]] = np.nan
    used, out = country_level_test(W, "JPN")
    # 既定値: min_n=100(行2は100国ちょうどで残る)、tail_frac=0.025(120国でk=3、100国でk=2.5)
    assert len(used) == 3
    assert out["record"][0] == 1
    assert out["tail"][3]["JPN"] == pytest.approx(1.0)
    assert out["tail"][3]["C050"] == pytest.approx(1 / 3)
    W.loc[2, cs[99]] = np.nan
    used2, out2 = country_level_test(W, "JPN")
    assert len(used2) == 2
    # keep_frac=0.5: 値のある指標が半分未満の国は比べる対象から外す
    W3 = W.copy()
    W3.loc[[0, 1], "C001"] = np.nan
    _, out3 = country_level_test(W3, "JPN", min_n=90)
    assert "C001" not in out3["record"][3].index


def test_exemplar_escaped_range_and_unnamed():
    bs = chr(92)
    assert exemplar_set("[" + bs + "x-z]") == {"x", "y", "z"}
    assert script_of(chr(0x0378)) is None


def test_exemplar_range_not_at_start():
    assert exemplar_set("[v w x-z]") == {"v", "w", "x", "y", "z"}


def test_rarity_scores():
    from scripts.core import rarity_scores
    V = pd.DataFrame({"unit": ["a", "b", "c", "d", "a", "b", "c", "d"],
                      "var": ["v1"] * 4 + ["v2"] * 4,
                      "value": ["x", "x", "x", "y", "p", "q", "q", "q"],
                      "group": ["G", "G", "H", "K", "G", "G", "H", "K"]})
    out, W = rarity_scores(V)
    # 重み: a,bは0.5ずつ、c,dは1。v1: x=2/3, y=1/3。v2: p=0.5/3, q=2.5/3
    assert out.loc["d", "score"] == pytest.approx((-np.log(1 / 3) - np.log(2.5 / 3)) / 2)
    assert out.loc["a", "score"] == pytest.approx((-np.log(2 / 3) - np.log(0.5 / 3)) / 2)
    # aのloo: グループGを除くとv1はx=1/2、v2のpは0 → 下限1e-3
    assert out.loc["a", "score_loo"] == pytest.approx((-np.log(0.5) - np.log(1e-3)) / 2)
    assert out.loc["c", "score_loo"] == pytest.approx((-np.log(1 / 2) - np.log(1.5 / 2)) / 2)
    assert (out.n == 2).all()
    assert W.loc[(W.unit == "a") & (W["var"] == "v2"), "freq"].item() == pytest.approx(0.5 / 3)
    V.loc[0, "value"] = np.nan
    out2, _ = rarity_scores(V)
    assert out2.loc["a", "n"] == 1
