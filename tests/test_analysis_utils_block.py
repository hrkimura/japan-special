import numpy as np
import pandas as pd


def test_block_scores_first_pc_standardized():
    from scripts.analysis_utils import block_scores
    rng = np.random.default_rng(0)
    g = rng.normal(size=40)
    Z = pd.DataFrame({"a1": g, "a2": g + 0.1 * rng.normal(size=40), "b1": rng.normal(size=40)},
                     index=[f"c{i}" for i in range(40)])
    owner = pd.Series({"a1": "A", "a2": "A", "b1": "B"})
    F = block_scores(Z, owner, ["A", "B"])
    assert list(F.columns) == ["A", "B"] and list(F.index) == list(Z.index)
    assert np.allclose(F.mean(), 0) and np.allclose(F.std(), 1)
    assert abs(np.corrcoef(F["A"], g)[0, 1]) > 0.99
    assert np.allclose(np.abs(F["B"]), np.abs((Z.b1 - Z.b1.mean()) / Z.b1.std()))
