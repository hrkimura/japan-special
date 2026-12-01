import numpy as np
import pandas as pd

from scripts import integrated_a60 as Y


def _S():
    idx = ["J", "a", "b", "c"]
    S = {m: pd.Series([3.0, 4.0, 1.0, 0.0], index=idx) for m in Y.M4}
    S["1位・最下位の割合"] = pd.Series([0.5, 0.1, np.nan, 0.2], index=idx)
    return S


def test_summarize_ranks_composite_and_m5():
    T, comp, m5 = Y.summarize(_S(), "J")
    assert T.set_index("方法").loc["LOF", ["順位", "単位の数"]].tolist() == [2, 4]
    rec = T.set_index("方法").loc["1位・最下位の割合"]
    assert rec["順位"] == 1 and rec["単位の数"] == 3 and np.isclose(rec["p"], 1 / 3)
    assert comp == (2, 3)  # 全ての方法に値のある J・a・c のうち、a に次いで2位
    assert m5[0] == 2 and np.isclose(m5[1], 2 / 4)
