"""分析AB: 事前知識なしのLiNGAMで、地形から出る向き(正解)をデータから推定できるかを確かめる。"""
import os
import sys
from multiprocessing import Pool

import lingam
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

SEEDS, NBOOT = range(5), 1000


def direction_share(P, cols, prefix="geo:"):
    """P: 出現確率(結果×原因)。(正しい向きの確率の合計の割合, 0.5以上の組のうち正しい向きが勝つ割合, 0.5以上の組の数)。"""
    g = [i for i, c in enumerate(cols) if c.startswith(prefix)]
    o = [i for i, c in enumerate(cols) if not c.startswith(prefix)]
    out = P[np.ix_(o, g)]  # 地形(原因)→ 地形以外(結果)
    inn = P[np.ix_(g, o)].T  # 地形以外(原因)→ 地形(結果)、同じ並びにそろえる
    share = out.sum() / (out.sum() + inn.sum())
    big = np.maximum(out, inn) >= 0.5
    win = float((out[big] > inn[big]).mean()) if big.any() else np.nan
    return float(share), win, int(big.sum())


def boot(args):
    X, s = args
    np.random.seed(s)
    return lingam.DirectLiNGAM(random_state=s).bootstrap(X, n_sampling=NBOOT).get_probabilities(min_causal_effect=0.1)


def main():
    import cross_lingam as O
    import cross_lingam_b as Z
    for name, F in [("分析O(143か国×21変数)", O.load(body1=True)), ("分析Z(56か国×11変数)", Z.load())]:
        cols = list(F.columns)
        order = lingam.DirectLiNGAM().fit(F.values).causal_order_
        pos = [order.index(i) + 1 for i, c in enumerate(cols) if c.startswith("geo:")]
        with Pool(5) as pool:
            P = np.array(pool.map(boot, [(F.values, s) for s in SEEDS])).mean(axis=0)
        share, win, n = direction_share(P, cols)
        print(f"== {name}", flush=True)
        print(f"  正しい向き(地形→)の確率の割合: {share:.3f}", flush=True)
        print(f"  確率0.5以上の組 {n}組のうち、正しい向きが勝つ割合: {win:.3f}", flush=True)
        print(f"  全データでの因果の順序の中の地形の位置: {pos}(全{len(cols)}変数)", flush=True)
        for gi, c in [(i, c) for i, c in enumerate(cols) if c.startswith("geo:")]:
            for oi, d in [(i, d) for i, d in enumerate(cols) if not d.startswith("geo:")]:
                if max(P[oi, gi], P[gi, oi]) >= 0.5:
                    print(f"    {c} → {d}: {P[oi, gi]:.2f}   逆向き: {P[gi, oi]:.2f}", flush=True)


if __name__ == "__main__":
    main()
