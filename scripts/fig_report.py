import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import country_level_test, exemplar_set, is_scale_free, script_of

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "savefig.dpi": 200})
JP, OTHER, INK, SUB = "#257de0", "#c4c4c4", "#191919", "#666666"
OUT = "results/figs"
rng = np.random.default_rng(0)

wc = pd.read_csv("data/wdi/WDICountry.csv")
NAME = dict(zip(wc["Country Code"], wc["Short Name"]))
NAME.update({"PRK": "North Korea", "EGY": "Egypt", "VNM": "Viet Nam", "CAF": "C. African Rep.", "SSD": "South Sudan",
             "SOM": "Somalia", "KOR": "Korea", "COD": "DR Congo", "TWN": "Taiwan", "HKG": "Hong Kong", "MAC": "Macao", "PRI": "Puerto Rico", "NIR": "N. Ireland"})


LANG = {"SPA": "Spanish", "ITA": "Italian", "FRA": "French", "ENG": "English", "DEU": "German", "CAT": "Catalan",
        "SRP": "Serbian", "EUS": "Basque", "FIN": "Finnish", "HUN": "Hungarian", "TUR": "Turkish", "THA": "Thai",
        "CMN": "Mandarin", "YUE": "Cantonese", "KOR": "Korean", "VIE": "Vietnamese", "JPN": "日本語"}


def nm(c):
    return NAME.get(c, c)


def strip(ax, s, target, title, fmt="{:.1f}", label_top=1, high_is_extreme=True, unit=""):
    """1つの指標の全ての国を横一列の点で描き、日本と最も極端な他国に名前を付ける。"""
    s = s.dropna()
    y = rng.uniform(-0.3, 0.3, len(s))
    other = s.index != target
    ax.scatter(s[other], y[other], s=14, color=OTHER, lw=0, zorder=2)
    ax.scatter(s[target], 0, s=70, color=JP, zorder=3, edgecolor="white", lw=1.5)
    ax.annotate(f"日本 {fmt.format(s[target])}{unit}", (s[target], 0), xytext=(0, 12), textcoords="offset points",
                ha="center", color=JP, fontsize=8.5, fontweight="bold")
    o = s[other].sort_values(ascending=not high_is_extreme)
    for c in o.index[:label_top]:
        ax.annotate(f"{nm(c)} {fmt.format(o[c])}", (o[c], 0), xytext=(0, -16), textcoords="offset points",
                    ha="center", color=SUB, fontsize=7.5)
    ax.axvline(s.median(), color=SUB, lw=0.8, ls=":")
    ax.set_yticks([])
    ax.set_ylim(-0.8, 0.8)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    rk = int((s >= s[target]).sum()) if high_is_extreme else int((s <= s[target]).sum())
    ax.text(1, 1.02, f"{rk}/{len(s)}位", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=SUB)


def ranked_dots(ax, s, target, title, n_label=3):
    """国ごとの割合を降順に並べた点。上位と日本に名前を付ける。"""
    s = s.sort_values(ascending=False)
    x = np.arange(1, len(s) + 1)
    col = [JP if c == target else OTHER for c in s.index]
    ax.scatter(x, s.values, s=[60 if c == target else 12 for c in s.index], color=col, zorder=3, lw=0)
    for k, (i, c) in enumerate([(i, c) for i, c in enumerate(s.index[:n_label + 1]) if c != target][:n_label]):
        ax.annotate(nm(c), (x[i], s.iloc[i]), xytext=(6, -9 * k), textcoords="offset points", fontsize=7, color=SUB, va="center")
    i = list(s.index).index(target)
    rk = int((s > s[target]).sum()) + 1
    tie = int((s == s[target]).sum()) - 1
    ax.annotate(f"日本({rk}位" + (f"、{tie}か国と同値" if tie else "") + ")", (x[i], s.iloc[i]), xytext=(8, 6), textcoords="offset points", fontsize=8.5,
                color=JP, fontweight="bold")
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.set_xlabel("順位")
    ax.set_ylabel("1位/最下位になる指標の割合")


# ---------- 図2: 記録の割合の分布(WDI・WVS・V-Dem)
def fig_records():
    d = pd.read_csv("data/wdi/WDICSV.csv")
    codes = set(wc["Country Code"][wc.Region.notna()])
    d = d[d["Country Code"].isin(codes)]
    v = d[[str(y) for y in range(2015, 2025)]].ffill(axis=1).iloc[:, -1]
    d = d.assign(v=v)[["Country Code", "Indicator Code", "Indicator Name", "v"]].dropna()
    wide = d.pivot(index="Indicator Code", columns="Country Code", values="v")
    names = d.drop_duplicates("Indicator Code").set_index("Indicator Code")["Indicator Name"]
    pop = wide.loc["SP.POP.TOTL"]
    free = [i for i in wide.index if is_scale_free(names[i])]
    _, o1 = country_level_test(wide.loc[free, pop.index[pop >= 1e6]], "JPN")
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0)
    _, o2 = country_level_test(W, "JPN", tail_frac=0.05, min_n=40)
    vd = pd.read_csv("data/vdem/vdem_latest.csv", low_memory=False)
    SUF = re.compile(r"_(codelow|codehigh|sd|osp|ord|mean|nr)(_|$)")
    cols = [c for c in vd.columns if re.match(r"v[23]", c) and not SUF.search(c) and pd.api.types.is_numeric_dtype(vd[c])]
    _, o3 = country_level_test(vd.set_index("country_text_id")[cols].T, "JPN")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (o, t) in zip(axs, [(o1, "経済・社会(WDI、654指標)"), (o2, "価値観(WVS第7波、779指標)"), (o3, "政治制度(V-Dem、514指標)")]):
        r, n, p, s = o["record"]
        ranked_dots(ax, s, "JPN", f"{t}\n日本 {r}/{n}位、p={p:.3f}")
    fig.tight_layout()
    fig.savefig(f"{OUT}/records.png")
    print("records:", [(o["record"][0], o["record"][1]) for o in (o1, o2, o3)])


# ---------- 図3: 日本が個別に極端な指標
def fig_extremes():
    wdi = pd.read_csv("data/wdi/WDICSV.csv", usecols=["Country Code", "Indicator Code"] + [str(y) for y in range(2015, 2025)])
    big = wdi[wdi["Indicator Code"] == "SP.POP.TOTL"].set_index("Country Code").iloc[:, 1:].ffill(axis=1).iloc[:, -1]
    reg = set(wc["Country Code"][wc.Region.notna()])
    big = set(big.index[(big >= 1e6)]) & reg
    age = wdi[wdi["Indicator Code"] == "SP.POP.65UP.TO.ZS"].set_index("Country Code").iloc[:, 1:].ffill(axis=1).iloc[:, -1]
    age = age[age.index.isin(big)]
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0)
    b = pd.read_csv("data/ncdrisc/NCD_RisC_Nature_2026_BMI_age_standardised_country.csv")
    b = b[(b.Year == 2024) & (b.Sex == "Women")]
    hi = set(wc["Country Code"][wc["Income Group"] == "High income"])
    uw = b[b.ISO.isin(hi)].set_index("ISO")["Prevalence of BMI<18.5 kg/m² (underweight)"] * 100
    tu = pd.read_csv("data/timeuse/oecd.csv")
    tu = tu[(tu.SEX == "_T") & (tu.Measure == "Paid work or study")].set_index("REF_AREA").OBS_VALUE
    pi = pd.read_csv("data/piaac/piaac2023_country_means.csv", index_col=0).literacy
    pi.index = ["JPN" if i == "Japan" else i for i in pi.index]
    c = pd.read_csv("papers/dl_coupe/supp/aaw2594_Data_file_S1.csv", sep="\t")
    c["SR"] = c.NS / c.Duration
    sr = c.groupby(["Language", "Speaker"]).SR.mean().groupby("Language").mean()
    sr.index = [i if i == "JPN" else LANG.get(i, i) for i in sr.index]
    panels = [
        (age, "65歳以上の割合(%、人口100万以上の国)", "{:.1f}", True, "%"),
        (W.loc["Q45=1"] * 100, "「権威をもっと尊重する」を良いとする割合(%、WVS7)", "{:.1f}", False, "%"),
        (W.loc["Q151=1"] * 100, "「国のために戦う」と答える割合(%、WVS7)", "{:.1f}", False, "%"),
        (W.loc["Q64=4"] * 100, "教会・宗教団体を「全く信頼しない」割合(%、WVS7)", "{:.1f}", True, "%"),
        (uw, "女性の低体重の割合(%、高所得国、2024)※探索的", "{:.1f}", True, "%"),
        (tu, "有償労働・学習の時間(分/日、OECD生活時間)", "{:.0f}", True, "分"),
        (pi, "大人の読解力の平均点(PIAAC 2023)", "{:.0f}", True, ""),
        (sr, "発話速度(音節/秒、17言語)", "{:.2f}", True, ""),
    ]
    fig, axs = plt.subplots(len(panels), 1, figsize=(8, 1.25 * len(panels)))
    for ax, (s, t, f, hi_ext, u) in zip(axs, panels):
        strip(ax, s, "JPN", t, fmt=f, high_is_extreme=hi_ext, unit=u)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(f"{OUT}/extremes.png")


# ---------- 図4: 過去の波での確認
def fig_waves():
    H = ["権威の尊重を「良い」が最少", "「国のために戦う」が最少", "宗教団体を「全く信頼しない」が最多",
         "「分からない」の回答率が最高", "回答のばらつきが最小"]
    R = {"第5波": [(1, 57), (1, 57), (1, 56), (50, 58), (1, 54)],
         "第6波": [(1, 60), (2, 60), (1, 60), (1, 60), (4, 60)],
         "第7波": [(1, 66), (1, 66), (1, 66), (1, 66), (2, 66)]}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    mk = {"第5波": "o", "第6波": "s", "第7波": "D"}
    col = {"第5波": "#257de0", "第6波": "#f47230", "第7波": "#00b894"}
    for j, (w, v) in enumerate(R.items()):
        for i, (r, n) in enumerate(v):
            ax.scatter(r / n, len(H) - 1 - i + (j - 1) * 0.18, marker=mk[w], s=46, color=col[w], zorder=3,
                       label=w if i == 0 else None, edgecolor="white", lw=0.8)
            ax.annotate(f"{r}/{n}", (r / n, len(H) - 1 - i + (j - 1) * 0.18), xytext=(6, 0), textcoords="offset points",
                        fontsize=6.5, color=SUB, va="center")
    ax.axvline(0.05, color=SUB, ls="--", lw=0.8)
    ax.text(0.05, -0.75, " 片側p=0.05", fontsize=7, color=SUB)
    ax.set_xscale("log")
    ax.set_xlim(0.012, 1.2)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1], ["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_yticks(range(len(H)), H[::-1])
    ax.set_xlabel("日本の順位/国の数(=片側の順位p値)")
    ax.set_ylim(-0.9, len(H) - 0.5)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_title("WVS: 上の3つは第5・6波でも確認、下の2つは確認されず(第7波は仮説を見つけた波)", loc="left", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(f"{OUT}/waves.png")


# ---------- 図5: 信頼は測り方で逆になる
def fig_trust():
    W = pd.read_csv("results/wvs_country_indicators.csv", index_col=0)
    g = pd.read_stata("data/gps/country.dta").set_index("isocode").trust
    d = pd.DataFrame({"wvs": W.loc["Q57=1"] * 100, "gps": g}).dropna()
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    o = d.drop("JPN")
    ax.scatter(o.wvs, o.gps, s=16, color=OTHER, lw=0)
    ax.scatter(d.wvs["JPN"], d.gps["JPN"], s=70, color=JP, edgecolor="white", lw=1.5, zorder=3)
    ax.annotate("日本", (d.wvs["JPN"], d.gps["JPN"]), xytext=(8, -3), textcoords="offset points", color=JP, fontweight="bold")
    for c in ["CHN", "USA", "DEU", "KOR", "NLD", "EGY"]:
        if c in d.index:
            ax.annotate(nm(c), (d.wvs[c], d.gps[c]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=SUB)
    r = d.corr().iloc[0, 1]
    ax.set_xlabel("WVS:「たいていの人は信頼できる」の割合(%)")
    ax.set_ylabel("GPS:「人はみな最善の意図を持つ」の自己評価(標準化)")
    ax.set_title(f"同じ「信頼」でも質問で日本の位置が変わる(両方にある{len(d)}か国、r={r:.2f})", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/trust.png")


# ---------- 図6: 言語(文法の珍しさ・文字体系・発話)
def fig_language():
    w = pd.read_csv("results/wals_scores.csv", index_col=0)
    gb = pd.read_csv("results/grambank_scores.csv", index_col=0)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, s, tgt, t, extra in [(axs[0, 0], w.score, "jpn", "WALS(321言語)", {"kor": "韓国語", "eng": "英語"}),
                                 (axs[0, 1], gb.score, "nucl1643", "Grambank(1,475言語)", {"kore1280": "韓国語", "ainu1240": "アイヌ語", "stan1293": "英語"})]:
        ax.hist(s, bins=40, color=OTHER)
        for code, lab in extra.items():
            if code in s.index:
                ax.axvline(s[code], color=SUB, lw=1, ls=":")
                ax.text(s[code], ax.get_ylim()[1] * 0.75, lab, rotation=90, fontsize=7, color=SUB, ha="right")
        ax.axvline(s[tgt], color=JP, lw=2)
        rk = int((s >= s[tgt]).sum())
        ax.text(s[tgt], ax.get_ylim()[1] * 0.95, f" 日本語 {rk}/{len(s)}位", color=JP, fontweight="bold", fontsize=8.5)
        ax.set_title(f"文法の珍しさ:{t}", loc="left")
        ax.set_xlabel("珍しさ(右ほど珍しい)")
        ax.set_ylabel("言語の数")
    ns = {}
    for p in sorted(__import__("pathlib").Path("data/cldr/x/package/main").iterdir()):
        if "-" in p.name or p.name == "und":
            continue
        ex = json.load(open(p / "characters.json"))["main"][p.name]["characters"].get("exemplarCharacters")
        if ex:
            ns[p.name] = len({script_of(x) for x in exemplar_set(ex)} - {None})
    ns = pd.Series(ns)
    vc = ns.value_counts().sort_index()
    ax = axs[1, 0]
    ax.bar(vc.index, vc.values, color=[JP if k == ns["ja"] else OTHER for k in vc.index], width=0.6)
    for k, v in vc.items():
        ax.text(k, v, f"{v}", ha="center", va="bottom", fontsize=8, color=SUB)
    ax.annotate("日本語だけ", (ns["ja"], 1), xytext=(0, 18), textcoords="offset points", ha="center", color=JP, fontweight="bold")
    ax.set_xticks(vc.index)
    ax.set_xlabel("主要な文字集合に含まれる文字体系の数")
    ax.set_ylabel("言語の数")
    ax.set_title(f"表記:複数の文字体系を併用する言語(CLDR、{len(ns)}言語)", loc="left")
    c = pd.read_csv("papers/dl_coupe/supp/aaw2594_Data_file_S1.csv", sep="\t")
    c["SR"] = c.NS / c.Duration
    sp = c.groupby(["Language", "Speaker"]).agg(SR=("SR", "mean"), ID=("ID", "first")).reset_index()
    L = sp.groupby("Language").agg(SR=("SR", "mean"), ID=("ID", "first"))
    ax = axs[1, 1]
    ax.scatter(L.ID, L.SR, s=[70 if i == "JPN" else 22 for i in L.index], color=[JP if i == "JPN" else OTHER for i in L.index], zorder=3)
    off = {"FIN": (4, 8), "SRP": (4, -2), "KOR": (4, -12), "CAT": (-4, -12), "ITA": (-40, 6), "TUR": (-42, -8),
           "THA": (-26, -4), "GER": (4, 2)}
    for i in L.index:
        ax.annotate(LANG.get(i, i), (L.ID[i], L.SR[i]), xytext=off.get(i, (4, 2)), textcoords="offset points",
                    fontsize=8.5 if i == "JPN" else 6.5, color=JP if i == "JPN" else SUB)
    xx = np.linspace(L.ID.min(), L.ID.max(), 50)
    ir = (L.SR * L.ID).median()
    ax.plot(xx, ir / xx, color=SUB, ls=":", lw=1)
    ax.text(0.98, 0.98, f"点線: 情報伝達率{ir:.0f} bit/秒(中央値)が一定の曲線", transform=ax.transAxes, fontsize=7, color=SUB, va="top", ha="right")
    ax.set_xlabel("情報密度(bit/音節)")
    ax.set_ylabel("発話速度(音節/秒)")
    ax.set_title("発話:速く話すが1音節の情報が少ない(Coupé et al. 2019)", loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/language.png")


# ---------- 図7: 民族誌
def fig_ethno():
    a = pd.read_csv("results/ea_scores.csv", index_col=0).score
    s = pd.read_csv("results/ea_states_scores.csv", index_col=0).score
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, x, t, extra in [(axs[0], a, f"全ての社会({len(a)})", {"Ec7": "アイヌ", "Ed7": "沖縄"}),
                            (axs[1], s, f"国家を持つ社会だけ({len(s)})", {"Ed7": "沖縄"})]:
        ax.hist(x, bins=40, color=OTHER)
        for code, lab in extra.items():
            if code in x.index:
                ax.axvline(x[code], color=SUB, lw=1, ls=":")
                ax.text(x[code], ax.get_ylim()[1] * 0.8, lab, rotation=90, fontsize=7, color=SUB, ha="right")
        ax.axvline(x["Ed5"], color=JP, lw=2)
        rk = int((x >= x["Ed5"]).sum())
        ax.text(x["Ed5"], ax.get_ylim()[1] * 0.95, f" 日本 {rk}/{len(x)}位", color=JP, fontweight="bold", fontsize=8.5)
        ax.set_title(f"Ethnographic Atlas:{t}", loc="left")
        ax.set_xlabel("珍しさ(右ほど珍しい)")
        ax.set_ylabel("社会の数")
    fig.tight_layout()
    fig.savefig(f"{OUT}/ethno.png")


# ---------- 図8: 統合データ
def fig_integrated():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, tier, t in [(axs[0], "A", "層A(155か国×1,011指標)"), (axs[1], "B", "層B(60か国×1,860指標)")]:
        d = pd.read_csv(f"results/integrated_{tier}_scores.csv", index_col=0)
        o = d.drop("JPN")
        ax.scatter(o.PC1, o.PC2, s=14, color=OTHER, lw=0)
        ax.scatter(d.PC1["JPN"], d.PC2["JPN"], s=70, color=JP, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate("日本", (d.PC1["JPN"], d.PC2["JPN"]), xytext=(6, 4), textcoords="offset points", color=JP, fontweight="bold")
        for c in ["KOR", "CHN", "USA", "DEU", "SGP", "HKG", "MNG"]:
            if c in d.index:
                ax.annotate(nm(c), (d.PC1[c], d.PC2[c]), xytext=(3, 3), textcoords="offset points", fontsize=7, color=SUB)
        ax.set_xlabel("第1主成分")
        ax.set_ylabel("第2主成分")
        ax.set_title(f"統合データのPCA:{t}", loc="left")
    f = pd.read_csv("results/integrated_A_factors.csv", index_col=0)["0"].sort_values(ascending=False)
    ax = axs[2]
    x = np.arange(1, len(f) + 1)
    ax.scatter(x, f.values, s=[60 if c == "JPN" else 10 for c in f.index], color=[JP if c == "JPN" else OTHER for c in f.index], lw=0, zorder=3)
    rk = int((f >= f["JPN"]).sum())
    ax.annotate(f"日本({rk}位)", (rk, f["JPN"]), xytext=(10, -4), textcoords="offset points", color=JP, fontweight="bold")
    ax.text(0.97, 0.97, "次点: " + "、".join(nm(c) for c in f.drop("JPN").index[:3]), transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=SUB)
    ax.set_xlabel("順位")
    ax.set_ylabel("因子得点")
    ax.set_title("層Aの第1因子(高齢化)の因子得点", loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/integrated.png")


# ---------- 図9: 経済的な選好(GPS)
def fig_gps():
    g = pd.read_stata("data/gps/country.dta").set_index("isocode")
    V = {"patience": "忍耐", "risktaking": "危険をとる", "posrecip": "正の互恵性", "negrecip": "負の互恵性", "altruism": "利他性", "trust": "信頼"}
    fig, axs = plt.subplots(len(V), 1, figsize=(8, 1.05 * len(V)))
    for ax, (k, lab) in zip(axs, V.items()):
        s = g[k]
        hi = (s >= s["JPN"]).sum() <= (s <= s["JPN"]).sum()
        strip(ax, s, "JPN", f"{lab}(76か国、世界平均0)", fmt="{:+.2f}", high_is_extreme=hi)
    fig.tight_layout(h_pad=0.8)
    fig.savefig(f"{OUT}/gps.png")


# ---------- 図10: 体格(高所得国の肥満と低体重)
def fig_body():
    b = pd.read_csv("data/ncdrisc/NCD_RisC_Nature_2026_BMI_age_standardised_country.csv")
    b = b[b.Year == 2024]
    hi = set(wc["Country Code"][wc["Income Group"] == "High income"])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, sex, lab in [(axs[0], "Women", "女性"), (axs[1], "Men", "男性")]:
        d = b[(b.Sex == sex)].set_index("ISO")
        ob = d["Prevalence of BMI>=30 kg/m² (obesity)"] * 100
        uw = d["Prevalence of BMI<18.5 kg/m² (underweight)"] * 100
        isH = d.index.isin(hi)
        ax.scatter(ob[~isH], uw[~isH], s=10, color="#e3e3e3", lw=0, label="高所得国以外")
        ax.scatter(ob[isH], uw[isH], s=16, color=OTHER, lw=0, label="高所得国")
        ax.scatter(ob["JPN"], uw["JPN"], s=70, color=JP, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(f"日本({ob['JPN']:.1f}%, {uw['JPN']:.1f}%)", (ob["JPN"], uw["JPN"]), xytext=(8, 0), textcoords="offset points", color=JP, fontweight="bold")
        for c in (["SGP", "KOR", "USA", "FRA"] if sex == "Women" else ["USA"]):
            ax.annotate(nm(c), (ob[c], uw[c]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=SUB)
        ax.set_xlabel("肥満(BMI≥30)の割合(%)")
        ax.set_ylabel("低体重(BMI<18.5)の割合(%)")
        ax.set_title(f"{lab}(2024、年齢調整、200か国)", loc="left")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/body.png")


# ---------- 図11: ISSPで真ん中を選ぶ割合
def fig_issp_mid():
    fig, ax = plt.subplots(figsize=(8, 2.8))
    res = {}
    for f, lab in [("ZA8000_v2-0-0", "2021年の調査\nテーマ: 健康と医療"), ("ZA10000_v2-0-0", "2022年の調査\nテーマ: 家族と性役割")]:
        d = pd.read_stata(f"data/issp/{f}.dta", convert_categoricals=False)
        w = d.WEIGHT_COM.fillna(1.0)
        mids = []
        for q in [c for c in d.columns if re.fullmatch(r"v\d+[a-z]?", c)]:
            x = pd.to_numeric(d[q], errors="coerce")
            ok = x >= 0
            if sorted(x[ok].unique()) != [1, 2, 3, 4, 5]:
                continue
            mids.append(((x[ok] == 3) * w[ok]).groupby(d.c_alphan[ok]).sum() / w[ok].groupby(d.c_alphan[ok]).sum())
        res[f"{lab}\n(5段階の{len(mids)}問の平均)"] = pd.concat(mids, axis=1).mean(axis=1) * 100
    for i, (lab, s) in enumerate(res.items()):
        y = i + rng.uniform(-0.06, 0.06, len(s))
        o = s.index != "JP"
        ax.scatter(s[o], y[o], s=14, color=OTHER, lw=0)
        ax.scatter(s["JP"], i, s=70, color=JP, edgecolor="white", lw=1.5, zorder=3)
        rk = int((s >= s["JP"]).sum())
        ax.annotate(f"日本 {s['JP']:.1f}%({rk}/{len(s)}位)", (s["JP"], i), xytext=(0, 10), textcoords="offset points", ha="center", color=JP, fontweight="bold", fontsize=8)
    ax.set_yticks([0, 1], list(res))
    ax.set_ylim(-0.4, 1.4)
    ax.set_xlabel("真ん中(どちらともいえない)を選ぶ割合の、質問についての平均(%)")
    ax.set_title("「日本人は真ん中を選ぶ」は調査によって成り立たない(ISSP)", loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/issp_mid.png")


# ---------- 図12: LiNGAMの辺の出現確率(種5通り×再標本化1,000回)
def fig_lingam():
    J = {"religion": "宗教心", "trust": "信頼", "aged65": "65歳以上", "fight_yes": "国のために戦う", "authority_good": "権威の尊重",
         "log_gdp": "1人あたりGDP", "fertility": "出生率", "life_exp": "平均寿命"}
    sets = [("results/lingam_vars_robust_edges.csv", "WVS7×WDI(8変数、61か国)"),
            ("results/integrated_A_blockscores_robust_edges.csv", "統合 層A(5ブロック、155か国)"),
            ("results/integrated_B_blockscores_robust_edges.csv", "統合 層B(6ブロック、60か国)")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for ax, (f, t) in zip(axs, sets):
        e = pd.read_csv(f).sort_values("p_min")
        lab = [f"{J.get(a, a)}→{J.get(b, b)}" for a, b in zip(e.cause, e.effect)]
        y = np.arange(len(e))
        ok = e.p_min >= 0.8
        ax.hlines(y, e.p_min, e.p_max, color=np.where(ok, JP, "#9a9a9a"), lw=5)
        ax.scatter((e.p_min + e.p_max) / 2, y, s=8, color="white", zorder=3)
        ax.set_yticks(y, lab, fontsize=7.5)
        ax.axvline(0.8, color=SUB, ls="--", lw=0.8)
        ax.set_xlim(0.4, 1.0)
        ax.set_title(f"{t}\n確かな辺(全ての種で0.8以上): {int(ok.sum())}本", loc="left", fontsize=9)
        ax.set_xlabel("辺の出現確率(種5通りの最小〜最大)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/lingam_edges.png")


# ---------- 図13: 統合データのLiNGAMの因果グラフ(ブロックの第1主成分)
def fig_dag():
    from matplotlib.patches import FancyArrowPatch
    # 第1主成分の向きを読みやすくそろえる(+1はそのまま、-1は反転)。results/block_pc_interp.txt の相関から決めた
    SIGN = {"A": {"WDI": -1, "体格": -1}, "B": {"体格": -1}}
    NODE = {"WDI": "発展\n(WDI)", "V-Dem": "自由民主主義\n(V-Dem)", "FAO": "肉・乳製品の多い食事\n(FAO)",
            "体格": "体格の大きさ\n(肥満↑・身長↑・低体重↓)", "地形": "起伏\n(地形)", "WVS": "伝統・宗教\n(WVS)"}
    out = open("results/integrated_output.txt").read().split("==== 層B")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, tier, txt in zip(axs, ["A", "B"], out):
        order = re.search(r"LiNGAM 順序: (.+)", txt).group(1).split(" → ")
        coef = {(a, b): float(v) for a, b, v in re.findall(r"^\s+(\S+) → (\S+): ([+-][0-9.]+)", txt, re.M)}
        sg = SIGN[tier]
        e = pd.read_csv(f"results/integrated_{tier}_blockscores_robust_edges.csv")
        n = len(order)
        ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        pos = {k: (np.cos(a), np.sin(a)) for k, a in zip(order, ang)}
        for k, (x, y) in pos.items():
            ax.text(x, y, NODE[k], ha="center", va="center", fontsize=8.5, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#888888", lw=0.8))
        for _, r in e.iterrows():
            a, b = r.cause, r.effect
            ok = r.p_min >= 0.8
            c = coef.get((a, b))
            if c is not None:
                c = c * sg.get(a, 1) * sg.get(b, 1)
            arr = FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>", mutation_scale=14, shrinkA=34, shrinkB=34,
                                  connectionstyle="arc3,rad=0.12", color=JP if ok else "#9a9a9a", lw=2.4 if ok else 1.2,
                                  ls="-" if ok else "--", zorder=2)
            ax.add_patch(arr)
            mx, my = (pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2
            lab = f"{(r.p_min + r.p_max) / 2:.2f}" + (f"\n係数{c:+.2f}" if c is not None else "")
            ax.text(mx * 1.08, my * 1.08, lab, fontsize=7, color=JP if ok else SUB, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.35, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        nC = 155 if tier == "A" else 60
        ax.text(-1.45, 1.42, "価値観なし(155か国)" if tier == "A" else "価値観あり(WVSのある60か国)", fontsize=11, color=INK, va="top")
    fig.text(0.01, 0.01, "数字は辺の出現確率(再標本化1,000回×種5通りの平均)と全データでの係数。青の実線は全ての種で0.8以上、灰色の破線は0.5以上0.8未満。",
             fontsize=8, color=SUB)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT}/dag.png")


# ---------- 図14: カテゴリ内LiNGAMの因果グラフ(尺度得点)
# 尺度の名前は、尺度に入った指標(results/within/*.txt と各 loadings.csv)から付けた
WITHIN_NAMES = {
    "wdi": {"F1": "若い人口構成", "F2": "女性の労働参加\nの低さ", "F3": "30〜39歳の多さ", "F4": "男性の就業率\nの低さ", "F5": "移民の割合", "F6": "中等教育の年限"},
    "vdem": {"F1": "自由民主主義", "F2": "汚職・不平等", "F3": "世襲の元首", "F4": "選挙のなさ", "F5": "議院内閣制\n(首相の権限)"},
    "fao": {"F1": "野菜", "F2": "魚介", "F3": "動物性脂肪・乳・\n酒の少なさ", "F4": "果物", "F5": "肉・砂糖", "F6": "オリーブ油\nの少なさ"},
    "wvs": {"F1": "仕事の義務・男性優位\nへの強い反対", "F2": "団体への\n名目的な所属", "F3": "組織への信頼\n(かなり)", "F4": "仕事の義務・男性優位\nへの強い賛成", "F5": "組織への信頼\n(非常に)", "F6": "その他"},
    "body": {"obese_Men": "男性の肥満", "under_Men": "男性の低体重", "obese_Women": "女性の肥満", "under_Women": "女性の低体重",
             "size": "体格の大きさ\n(肥満↑・低体重↓)"},
    "geo": {"F1": "起伏", "F2": "高緯度", "F3": "内陸"},
}
WITHIN_TITLE = {"wdi": "経済・社会(WDI、156か国)", "vdem": "政治制度(V-Dem、156か国)", "fao": "食(FAO、145か国)",
                "wvs": "価値観(WVS、61か国)", "body": "体格(158か国)", "geo": "地形(157か国)"}


def draw_graph(ax, nodes, edges, title):
    from matplotlib.patches import FancyArrowPatch
    n = len(nodes)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = {k: (np.cos(a), np.sin(a)) for k, a in zip(nodes, ang)}
    for k, (x, y) in pos.items():
        ax.text(x, y, nodes[k], ha="center", va="center", fontsize=7.5, color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#888888", lw=0.8))
    for _, r in edges.iterrows():
        ok = r.p_min >= 0.8
        ax.add_patch(FancyArrowPatch(pos[r.cause], pos[r.effect], arrowstyle="-|>", mutation_scale=12, shrinkA=26, shrinkB=26,
                                     connectionstyle="arc3,rad=0.12", color=JP if ok else "#a8a8a8", lw=2.4 if ok else 1.0,
                                     ls="-" if ok else "--", zorder=2))
        if ok:
            mx, my = (pos[r.cause][0] + pos[r.effect][0]) / 2, (pos[r.cause][1] + pos[r.effect][1]) / 2
            ax.text(mx, my, f"{r.coef:+.2f}", fontsize=7.5, color=JP, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.4, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-1.5, 1.52, title, fontsize=9, color=INK, va="top")


def fig_within():
    fig, axs = plt.subplots(2, 3, figsize=(14, 9.5))
    for ax, k in zip(axs.flat, WITHIN_TITLE):
        e = pd.read_csv(f"results/within_{k}_edges.csv")
        F = pd.read_csv(f"results/within_{k}_factors.csv", index_col=0)
        nodes = {c: WITHIN_NAMES[k].get(c, c) for c in F.columns}
        ok = int((e.p_min >= 0.8).sum())
        draw_graph(ax, nodes, e, f"{WITHIN_TITLE[k]}\n確かな辺 {ok}本")
    fig.text(0.01, 0.01, "青の実線: 全ての種で出現確率0.8以上の辺(数字は係数)。灰色の破線: 出現確率0.5以上0.8未満。再標本化1,000回×種5通り。",
             fontsize=8.5, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT}/within_dag.png")


# ---------- 図15: カテゴリ間LiNGAM(確かな辺だけ)
def fig_cross():
    from matplotlib.patches import FancyArrowPatch
    e = pd.read_csv("results/cross_edges.csv")
    e = e[e.p_min >= 0.8]
    order = ["vdem", "geo", "fao", "wdi", "body"]
    title = {"geo": "地形", "body": "体格", "fao": "食", "wdi": "経済・社会", "vdem": "政治制度"}
    cols = {k: list(pd.read_csv(f"results/within_{k}_factors.csv", index_col=0).columns) for k in order}
    cols["body"] = ["size"]  # 分析Oの計算し直しで体格は1因子
    pos = {}
    for x, k in enumerate(order):
        n = len(cols[k])
        for i, c in enumerate(cols[k]):
            pos[f"{k}:{c}"] = (x * 3.0, ((n - 1) / 2 - i) * 1.1)
    fig, ax = plt.subplots(figsize=(14, 6.6))
    used = set(e.cause) | set(e.effect)
    for k in order:
        ax.text(order.index(k) * 3.0, 3.75, title[k], ha="center", fontsize=10.5, color=INK, fontweight="bold")
        for c in cols[k]:
            v = f"{k}:{c}"
            ax.text(*pos[v], WITHIN_NAMES[k].get(c, c), ha="center", va="center", fontsize=8,
                    color=INK if v in used else "#b0b0b0", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888" if v in used else "#e0e0e0", lw=0.8))
    for _, r in e.iterrows():
        a, b = pos[r.cause], pos[r.effect]
        same = r.cause.split(":")[0] == r.effect.split(":")[0]
        geo = r.cause.startswith("geo:")
        col = "#8c8c8c" if geo else JP
        rad = -0.9 if same else 0.12
        # 同じカテゴリ内の隣り合う変数の辺は短いので、端を詰めすぎると破線の区切りが見えなくなる
        sh = 14 if same else 34
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, shrinkA=sh, shrinkB=sh,
                                     connectionstyle=f"arc3,rad={rad}", color=col, lw=2.0,
                                     ls="-" if r.coef > 0 else (0, (3, 2)), zorder=2))
        if same:
            lx, ly = a[0] - 0.75, (a[1] + b[1]) / 2
        else:
            lx, ly = a[0] + 0.62 * (b[0] - a[0]), a[1] + 0.62 * (b[1] - a[1])
        ax.text(lx, ly, f"{r.coef:+.2f}", fontsize=7.5, color=col, ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(-1.4, 4 * 3.0 + 1.9)
    ax.set_ylim(-3.6, 4.1)
    ax.axis("off")
    fig.text(0.01, 0.015, "全ての種で出現確率0.8以上の辺だけを描いた(143か国、21変数。体格は1因子、再標本化1,000回×種5通り)。数字は係数、実線は正、破線は負。\n"
             "灰色は地形から出る辺で、向きは仮定による。青の辺の向きはデータから推定したが、地形を使った確認では向きの推定は信頼できなかった(本文参照)。", fontsize=8.5, color=SUB)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/cross_dag.png")


# ---------- 表1: WVSの各波の調査時期(note には表の機能がないので画像にする)
DATA_TABLE = [
    ("国", "経済・社会", "WDI(世界銀行)", "158か国(人口100万以上)", "654指標", "2015〜2024年の最新値"),
    ("国", "政治制度", "V-Dem v16", "179か国", "514指標", "2025年"),
    ("国", "食", "FAO 食料需給表", "182地域", "101品目", "2024年"),
    ("国", "統合A", "上の3つ+体格・地形", "155か国", "1,011指標", "上の各データの年"),
    ("国", "統合B", "統合A+WVS第7波", "60か国", "1,860指標", "上の各データの年"),
    ("言語", "文法", "WALS", "321言語", "190特徴", "主に1955〜1999年の文法書(日本語1986年)"),
    ("言語", "文法", "Grambank 1.0.3", "1,475言語", "195特徴", "主に1955〜2016年の文法書(日本語1986年)"),
    ("価値観・選好", "価値観", "WVS第7波", "66か国", "779指標(257質問)", "2017〜2023年(日本2019年)"),
    ("価値観・選好", "価値観(確認†)", "WVS第5・6波", "58・60か国", "図4の5項目", "2004〜2016年(日本2005・2010年)"),
    ("価値観・選好", "価値観", "ISSP 2021 健康と医療", "30か国", "278指標", "2021〜2024年(日本2021年)"),
    ("価値観・選好", "価値観", "ISSP 2022 家族と性役割", "32か国", "215指標", "2021〜2025年(日本2022年)"),
    ("価値観・選好", "経済的な選好", "GPS", "76か国", "6指標", "2012年"),
    ("民族誌", "民族誌", "Ethnographic Atlas", "939社会", "91変数", "主に1830〜1950年(日本1950年)"),
    ("民族誌", "民族誌", "SCCS", "182社会", "754変数", "主に1650〜1958年(日本1950年)"),
    ("個別", "体格", "NCD-RisC", "200か国", "5指標", "2019〜2024年"),
    ("個別", "大人の能力", "PIAAC 2023", "31か国", "3指標", "2023年"),
    ("個別", "文字・発話ほか", "CLDR、Coupé et al.、OECDなど", "17〜251", "43指標", "各資料"),
]


def fig_data_table():
    """表1: 使ったデータの一覧(図1の13のデータと、個別の指標だけで使ったデータ)。"""
    head = ("", "分野", "データ", "比べた単位", "指標・変数", "時点")
    rows = [r if i == 0 or DATA_TABLE[i - 1][0] != r[0] else ("",) + r[1:] for i, r in enumerate(DATA_TABLE)]
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=head, loc="center", cellLoc="left",
                 colWidths=[0.09, 0.11, 0.22, 0.14, 0.13, 0.31])
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 1.45)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.visible_edges = "B"
        if r == 0:
            cell.set_text_props(fontweight="bold", color=INK)
        else:
            cell.set_text_props(color=INK, fontweight="bold" if c == 0 else "normal")
    fig.tight_layout()
    fig.savefig(f"{OUT}/data_table.png")


def fig_wave_table():
    rows = [("第5波", "2004〜2009年", "2005年", "58か国"), ("第6波", "2010〜2016年", "2010年", "60か国"),
            ("第7波", "2017〜2023年", "2019年", "66か国")]
    head = ("波", "全体の調査期間", "日本の調査年", "比べた国の数(最大)")
    fig, ax = plt.subplots(figsize=(6.4, 1.7))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=head, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(fontweight="bold", color=INK)
        else:
            cell.set_text_props(color=INK)
    fig.tight_layout()
    fig.savefig(f"{OUT}/wave_table.png")


def fig_cross_b():
    """分析Z: 価値観を含む11変数(56か国)のカテゴリ間の因果グラフ。"""
    e = pd.read_csv("results/cross_b_edges.csv")
    cols = ["wdi:F1", "vdem:F1", "vdem:F2", "fao:F3", "wvs:F1", "fao:F5", "body:size", "wvs:F3", "geo:F1", "geo:F2", "wdi:F3"]
    head = {"wdi": "経済", "vdem": "政治", "fao": "食", "wvs": "価値観", "geo": "地形"}
    nodes = {c: f"{head[c.split(':')[0]]}: " + WITHIN_NAMES[c.split(":")[0]][c.split(":")[1]].replace("\n", "") for c in cols if c != "body:size"}
    nodes = {c: nodes.get(c, "体格: 体格の大きさ") for c in cols}
    nodes = {k: v if len(v) <= 12 else v[:v.index(":") + 2] + "\n" + v[v.index(":") + 2:] for k, v in nodes.items()}
    fig, ax = plt.subplots(figsize=(7.5, 7.0), dpi=150)
    draw_graph(ax, nodes, e[e.p_min >= 0.6], "価値観を含む因果グラフ(56か国、11変数)")
    fig.text(0.01, 0.015, "実線は全ての種で出現確率0.8以上の辺(数字は係数)、灰色の破線は0.6以上0.8未満の辺。\n"
             "各カテゴリの尺度を寄与の大きい2つに絞り、体格は1因子にした。地形には他から矢印が入らないと仮定。", fontsize=8, color=SUB)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/cross_dag_b.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["records", "extremes", "waves", "trust", "language", "ethno", "integrated", "gps", "body", "issp_mid", "lingam", "dag", "within", "cross", "data_table"]
    for w in which:
        globals()[f"fig_{w}"]()
        print("ok", w)
