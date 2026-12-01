import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scripts import cross_lingam as L  # noqa: E402


def _write(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    rng = np.random.default_rng(0)
    idx = [f"c{i}" for i in range(30)]
    pd.DataFrame({"F1": rng.normal(size=30), "F2": rng.normal(size=30)}, index=idx).to_csv(d / "within_geo_factors.csv")
    g = rng.normal(size=29)
    pd.DataFrame({"obese_Men": g, "under_Men": -g + 0.3 * rng.normal(size=29), "obese_Women": g + 0.3 * rng.normal(size=29),
                  "under_Women": -g + 0.3 * rng.normal(size=29)}, index=idx[1:]).to_csv(d / "within_body_factors.csv")


def test_load_body_raw_or_one_factor(tmp_path, monkeypatch):
    _write(tmp_path)
    monkeypatch.chdir(tmp_path)
    F4 = L.load(["geo", "body"])
    assert list(F4.columns) == ["geo:F1", "geo:F2", "body:obese_Men", "body:under_Men", "body:obese_Women", "body:under_Women"]
    F1 = L.load(["geo", "body"], body1=True)
    assert list(F1.columns) == ["geo:F1", "geo:F2", "body:size"] and len(F1) == 29
    assert np.allclose(F1.mean(), 0) and np.allclose(F1.std(), 1)
    assert np.corrcoef(F1["body:size"], F4["body:obese_Men"])[0, 1] > 0.9
