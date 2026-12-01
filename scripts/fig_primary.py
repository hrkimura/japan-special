import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = "Noto Sans CJK JP"
sys.path.insert(0, os.path.dirname(__file__))
from fig_layout import C, CATEG, COLS, DATA, FEW_IND, MEAN, NA, NUMERIC, draw_groups  # noqa: E402

# 事前登録した検定(主要・副次)。(データ, 方法, 日本の順位の表示, 単位の数, p)。値は results/summary.md から。
# 順位の表示はpの分子(日本と同じかより極端な数)と同じ。1位・最下位は同点を 1/k 件ずつ分けて数える
PRE = [
    ("WDI", "rec", 19, 158, 0.120), ("WDI", "tail", 20, 158, 0.127),
    ("V-Dem", "rec", 93, 179, 0.520), ("V-Dem", "tail", 40, 179, 0.23),
    ("FAO", "rec", 172, 182, 0.945), ("FAO", "tail", 86, 182, 0.47),
    ("WVS第7波", "rec", 6, 66, 0.091), ("WVS第7波", "tail", 5, 66, 0.076), ("WVS第7波", "gst", 12, 66, 0.18),
    ("WVS第7波", "sd", 43, 66, 0.65), ("WVS第7波", "od", 3, 66, 0.045), ("WVS第7波", "lof", 3, 66, 0.045),
    ("ISSP 2021", "rec", 2, 30, 0.067), ("ISSP 2021", "tail", 2, 30, 0.067), ("ISSP 2021", "gst", 5, 30, 5 / 30),
    ("ISSP 2022", "rec", 10, 32, 0.3125), ("ISSP 2022", "tail", 16, 32, 0.5), ("ISSP 2022", "gst", 16, 32, 0.5),
    ("GPS", "mah", 21, 76, 0.276),
    ("WALS", "rare", 190, 321, 0.59), ("Grambank", "rare", 484, 1475, 0.328),
    ("Ethnographic Atlas", "rare", 48, 939, 0.051), ("SCCS", "rare", 66, 183, 0.361),
    ("統合A", "sd", 10, 155, 0.065), ("統合A", "od", 92, 155, 0.594), ("統合A", "kpca", 81, 155, 0.523),
    ("統合A", "lof", 25, 155, 0.161),
    ("統合B", "sd", 7, 60, 0.117), ("統合B", "od", 21, 60, 0.350), ("統合B", "kpca", 18, 60, 0.300),
    ("統合B", "lof", 4, 60, 0.067),
]
NAME = {"1位・最下位の割合": "rec", "上下の数%に入る割合": "tail", "マハラノビス距離": "mah", "平均の不一致率": "gst", "PCA 主成分空間での距離": "sd", "PCA 直交距離": "od", "カーネルPCA 再構成誤差": "kpca", "LOF": "lof", "LiNGAM 外生的な誤差": "lingam"}
cells = {(d, C[m]): (r, n, p, False) for d, m, r, n, p in PRE}
FM = pd.read_csv("results/fill_matrix.csv")
for _, x in FM[~FM["方法"].str.contains("LiNGAM")].iterrows():
    cells[(x["データ"], C[NAME[x["方法"]]])] = (int(x["順位"]), int(x["国の数"]), float(x["p"]), True)
# 分析Vの「元の方法」は、PCAを正確な計算に直したうえで分析T・Uと同じ前処理で計算し直したもの
V = pd.read_csv("results/impute_sensitivity.csv").query("補い方 == '元の方法'").dropna(subset=["方法"])
for _, x in V.iterrows():
    if x["データ"] not in ("統合A", "統合B") and (x["データ"], x["方法"]) != ("Grambank", "平均の不一致率"):
        cells[(x["データ"], C[NAME[x["方法"]]])] = (int(x["順位"]), int(x["単位の数"]), float(x["順位"]) / x["単位の数"], True)
FR = pd.read_csv("results/fill_rest.csv")
for _, x in FR[~FR["方法"].str.contains("LiNGAM")].iterrows():
    cells[(x["データ"], C[NAME[x["方法"]]])] = (int(x["順位"]), int(x["単位の数"]), float(x["p"]), True)
for d in FEW_IND:
    cells.pop((d, C["rec"]), None)
BINS = [(0.05, "#1757ac", "white", "上位5%以内"), (0.10, "#84b9f3", "#191919", "上位10%以内"),
        (1.01, "#f4f4f4", "#191919", "それ以外")]
ink, sub = "#191919", "#666666"
nr, nc = len(DATA), len(COLS)
fig, ax = plt.subplots(figsize=(11.5, 9.6), dpi=150)
for i, (d, field) in enumerate(DATA):
    for j, m in enumerate(COLS):
        x, y = j, nr - 1 - i
        if (d, m) in NA and (d, m) not in cells:
            ax.add_patch(Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, color="white", ec="#e4e4e4", lw=0.8))
            ax.text(x + 0.5, y + 0.5, "−", ha="center", va="center", fontsize=10, color="#999999")
            continue
        if (d, m) not in cells:
            ax.add_patch(Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, color="white", ec="#e4e4e4", lw=0.8))
            continue
        r, n, p, _ = cells[(d, m)]
        fc, tc, _ = next((c, t, l) for b, c, t, l in BINS if p <= b + 1e-12)
        ax.add_patch(Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, color=fc, lw=0))
        # 記録が0件なら全ての国が日本以上(p=1)。順位は記録が1件以上ある国の数+1
        rk = r if isinstance(r, str) else f"{r}位(記録0件)" if m == C["rec"] and p == 1.0 else f"{r}位"
        ax.text(x + 0.5, y + 0.62, rk, ha="center", va="center", fontsize=9, color=tc, fontweight="bold")
        ax.text(x + 0.5, y + 0.3, f"/{n}", ha="center", va="center", fontsize=8, color=tc)
    ax.text(-0.12, nr - 1 - i + 0.62, d, ha="right", va="center", fontsize=9.5, color=ink)
    ax.text(-0.12, nr - 1 - i + 0.3, field, ha="right", va="center", fontsize=7.5, color=sub)
j0 = 0
for h, ms in MEAN:
    ax.text(j0 + len(ms) / 2, nr + 1.55, h, ha="center", va="center", fontsize=9.5, color=ink, fontweight="bold")
    ax.plot([j0 + 0.08, j0 + len(ms) - 0.08], [nr + 1.05] * 2, color=sub, lw=1)
    for k, m in enumerate(ms):
        ax.text(j0 + k + 0.5, nr + 0.5, m, ha="center", va="center", fontsize=7.5, color=ink)
    if j0 > 0:
        ax.plot([j0, j0], [0, nr + 1.0], color="#999999", lw=1)
    j0 += len(ms)
draw_groups(ax, -2.55, nc)
ax.set_xlim(-2.85, nc + 0.35)
ax.set_ylim(-1.3, nr + 2.1)
ax.axis("off")
for k, (b, c, t, l) in enumerate(BINS):
    ax.add_patch(Rectangle((k * 1.7, -1.1), 0.35, 0.5, color=c, ec="#cccccc", lw=0.5))
    ax.text(k * 1.7 + 0.45, -0.85, l, va="center", fontsize=8, color=ink)
fig.text(0.02, 0.985, "日本はどの意味で外れているか: 特殊さの意味×データ×方法ごとの日本の順位",
         fontsize=12, color=ink, va="top")
fig.text(0.02, 0.957, "順位は日本と同じかより極端な単位の数で、色はそれが単位の数の5%・10%以内か。\n上下の数%は WDI・V-Dem・FAO・統合 2.5%、WVS 5%、ISSP 10%。−は原理的に計算できない、指標が少なすぎる、または①とほぼ同じになる組み合わせ",
         fontsize=8.5, color=sub, va="top")
fig.subplots_adjust(left=0.01, right=0.99, top=0.915, bottom=0.01)
fig.savefig("results/figs/primary_tests.png")

from statsmodels.stats.multitest import multipletests
T = pd.DataFrame([(d, m.replace("\n", ""), r, n, p) for (d, m), (r, n, p, _) in cells.items()], columns=["データ", "方法", "順位", "単位の数", "p"])
T["Holm(同じデータ内)"] = T.groupby("データ")["p"].transform(lambda s: multipletests(s, method="holm")[1])
T.to_csv("results/fig1_cells.csv", index=False)
print(f"マス {len(T)}件、補正前 p<0.05 {int((T.p < 0.05).sum())}件、Holm後 p<0.05 {int((T['Holm(同じデータ内)'] < 0.05).sum())}件")
print(T[T.p < 0.05].to_string(index=False))
