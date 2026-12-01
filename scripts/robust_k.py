"""分析S: PCAの成分数とLOFの近傍数を変えたときの日本の順位。"""
import json, re, sys
import pandas as pd

sys.path.insert(0, "scripts")
from analysis_utils import setting_ranks

KS, ks = [2, 3, 5, 8, 10, 15], [3, 5, 8, 10, 15]
T = "JPN"


def wvs_matrix(drop=()):
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0)
    W = W.drop(index=list(drop)).T
    W = W.loc[:, W.isna().mean() <= 0.10]
    X = W.fillna(W.median())
    X = X.loc[:, X.std() > 0]
    return (X - X.mean()) / X.std()


def neutral_indicators():
    cb = json.load(open("results/wvs_codebook.json"))
    neu = re.compile(r"neither|don't mind|hard to say|neutral|both|depends|other answer", re.I)
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0, usecols=[0])
    out = []
    for i in W.index:
        if "=" in i:
            q, v = i.split("=")
            if neu.search(cb.get(q, {}).get("cats", {}).get(v, "")):
                out.append(i)
    return out


if __name__ == "__main__":
    import types
    # integrated.py は読み込み時に lingam を import するが、ここでは build しか使わないので、未インストールの環境でも動くようにする
    sys.modules.setdefault("lingam", types.ModuleType("lingam"))
    import integrated as M
    data = {
        "WVS第7波": wvs_matrix(),
        "WVS第7波(中立を除く)": wvs_matrix(neutral_indicators()),
        "統合A": M.build(M.TIERS["A"], M.COUNTRIES)[0],
        "統合B": M.build(M.TIERS["B"], M.WVS_C)[0],
    }
    rows = []
    for name, Z in data.items():
        print(f"{name}: {Z.shape}", flush=True)
        rows.append(setting_ranks(Z, T, KS, ks).assign(データ=name))
    R = pd.concat(rows)
    R.to_csv("results/robust_k.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(R.pivot_table(index=["データ", "方法"], columns="設定", values="順位", sort=False))
        print("\np<0.10 の設定の数 / 設定の数")
        print(R.assign(s=R.p < 0.10).groupby(["データ", "方法"], sort=False).s.agg(["sum", "count"]))
