import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bli_own_standard import own_position, read_weights, topic_scores


def test_read_weights(tmp_path):
    p = tmp_path / "w.tsv"
    p.write_text("country\tA\tB\tnumResponses\nTOTAL\t0.5\t0.5\t9\nJPN\t0.2\t0.6\t3\nUSA\t0.1\t0.1\t4\n")
    w, n = read_weights(p)
    assert list(w.index) == ["JPN", "USA"] and list(w.columns) == ["A", "B"]
    assert w.loc["JPN", "A"] == pytest.approx(0.25) and w.loc["USA", "B"] == pytest.approx(0.5)
    assert n["USA"] == 4


def test_topic_scores():
    norm = pd.DataFrame({"a1": [0.2, "~0.4"], "a2": [0.4, 0.8], "b1": [1.0, 0.0]}, index=["X", "Y"])
    dims = [{"id": "A", "indicators": ["a1", "a2"]}, {"id": "B", "indicators": ["b1"]}]
    s = topic_scores(norm, dims)
    assert s.loc["X", "A"] == pytest.approx(0.3) and s.loc["Y", "A"] == pytest.approx(0.6)
    assert s.loc["Y", "B"] == 0.0


def test_own_position():
    S = pd.DataFrame({"A": [1.0, 0.0, 0.5], "B": [0.0, 1.0, 0.5]}, index=["X", "Y", "Z"])
    W = pd.DataFrame({"A": [1.0, 0.0, 0.6], "B": [0.0, 1.0, 0.4]}, index=["X", "Y", "Z"])
    pos, rank = own_position(W, S)
    # X は A だけを重視して1位、Y は B だけで1位、Z は 0.6:0.4 で X(0.6)> Z(0.5)> Y(0.4) の2位
    assert rank.to_dict() == {"X": 1, "Y": 1, "Z": 2}
    assert pos["X"] == 1.0 and pos["Z"] == pytest.approx(0.5)


def test_own_position_ties_take_better_rank_and_uses_weight_columns():
    S = pd.DataFrame({"A": [0.5, 0.5, 0.0], "B": [9.0, 0.0, 0.0]}, index=["X", "Y", "Z"])
    W = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=["X", "Y", "Z"])
    pos, rank = own_position(W, S)
    assert rank.to_dict() == {"X": 1, "Y": 1, "Z": 3} and pos["Z"] == 0.0
