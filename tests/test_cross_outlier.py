import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analysis_utils import loo_residual_scores  # noqa: E402
from cross_outlier import fit_with  # noqa: E402


def test_fit_with_prior_and_outlier():
    rng = np.random.default_rng(0)
    n = 150
    g = rng.uniform(-1, 1, n)
    y = 1.5 * g + 0.3 * rng.uniform(-1, 1, n)
    z = -1.0 * y + 0.3 * rng.uniform(-1, 1, n)
    z[7] += 2.0
    F = pd.DataFrame({"geo:a": g, "y": y, "z": z})
    fit = fit_with(list(F.columns))
    B = fit(F.values - F.values.mean(0))
    assert (B[0, 1:] == 0).all()               # 地形には他から矢印が入らない
    assert B[1, 0] > 1 and B[2, 1] < -0.5      # 真の構造 g→y→z
    sc = loo_residual_scores(F, fit)
    assert sc.idxmax() == 7
