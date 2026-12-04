import numpy as np
import pandas as pd

from scripts.stagnation_crisis import episode_metrics, episodes, local_projection, rank_worst


def test_episode_metrics():
    years = range(1980, 2010)
    lny = pd.Series([0.02 * (y - 1980) + (-0.1 if y >= 1995 else 0) for y in years],
                    index=pd.MultiIndex.from_product([["A"], years]))
    r = episode_metrics(lny, "A", 1995, h=10)
    assert np.isclose(r["g"], 0.02 * 10 - 0.1)
    assert np.isclose(r["pre_trend"], 0.02)
    assert np.isclose(r["loss"], -0.1)


def test_episodes_filters_year_and_flag():
    d = pd.DataFrame({"iso": ["A", "A", "A", "B"], "year": [1940, 1950, 1990, 2000], "crisisJST": [1, 1, 1, 0]})
    assert episodes(d) == [("A", 1950), ("A", 1990)]


def test_rank_worst():
    m = pd.DataFrame({"x": [-0.5, -0.1, 0.0, 0.3]}, index=["J", "a", "b", "c"])
    assert rank_worst(m, "J", "x") == (1, 4)
    m.loc["a", "x"] = -0.5
    assert rank_worst(m, "J", "x") == (2, 4)


def test_local_projection_recovers_impulse_response():
    rng = np.random.default_rng(0)
    rows = []
    true = {h: -0.02 * min(h + 1, 4) for h in range(11)}
    for c in range(30):
        # 危機は年ごとに独立に起こす(重複なしで回数を決めると、危機の近くで別の危機が起きにくくなり推定がずれる)
        level, crisis_years = 0.0, {y for y in range(1950, 2010) if rng.random() < 0.05}
        effect = np.zeros(80)
        for i, y in enumerate(range(1940, 2020)):
            if y in crisis_years:
                for h in range(11):
                    if i + h < 80:
                        effect[i + h] += true[h] - (true[h - 1] if h else 0)
            level += 0.02 + rng.normal(scale=0.005) + effect[i]
            rows.append({"iso": f"C{c}", "year": y, "lny": level, "crisisJST": float(y in crisis_years)})
    d = pd.DataFrame(rows)
    lp = local_projection(d, exclude=("JPN",))
    # 国の固定効果を入れた局所射影は、長い h で0の側に少し偏る(各国の危機の回数が標本で決まっているため)ので、
    # 真の値と比べるのは短い h だけにし、全ての h は独立な実装と一致することを確かめる
    assert np.allclose(lp.beta[:4], [true[h] for h in range(4)], atol=0.004)
    from linearmodels.panel import PanelOLS
    dd = d.sort_values(["iso", "year"]).copy()
    gr = dd.groupby("iso").lny
    dd["dl1"], dd["dl2"] = gr.shift(1) - gr.shift(2), gr.shift(2) - gr.shift(3)
    for h in (0, 5, 10):
        df = dd.assign(y=gr.shift(-h) - gr.shift(1))
        df = df[df.year >= 1950].dropna(subset=["y", "dl1", "dl2"]).set_index(["iso", "year"])
        ref = PanelOLS(df.y, df[["crisisJST", "dl1", "dl2"]], entity_effects=True).fit(cov_type="clustered",
                                                                                     cluster_entity=True)
        assert np.isclose(lp.beta[h], ref.params["crisisJST"], atol=1e-10)
        assert np.isclose(lp.se[h], ref.std_errors["crisisJST"], rtol=0.1)
    assert (lp.se > 0).all() and lp.n.iloc[0] > lp.n.iloc[-1] and list(lp.h) == list(range(11))
    lp2 = local_projection(d, exclude=("C0",))
    assert lp2.n.iloc[0] < lp.n.iloc[0]
