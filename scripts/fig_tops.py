"""図1と同じ表の形で、各マスの1位の単位と、行(データ)ごとの平均順位の上位3を描く(分析X、記述的)。"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = "Noto Sans CJK JP"
sys.path.insert(0, os.path.dirname(__file__))
from analysis_utils import at_least  # noqa: E402
from fig_layout import COLS, DATA, MEAN, NA, draw_groups  # noqa: E402

# ranking_cells.csv の方法名 → 図1の列。WVS・ISSPの「平均の隔たり」はG_ST、カテゴリのデータでは平均の不一致率
COL = {"1位・最下位の割合": 0, "上下の数%に入る割合": 1, "値の珍しさ": 2, "平均の隔たり": 3, "平均の不一致率": 3,
       "PCA 主成分空間での距離": 4, "マハラノビス距離": 5, "PCA 直交距離": 6, "カーネルPCA 再構成誤差": 7,
       "LOF": 8}
JAPAN = {"JPN", "JP", "Japan", "jpn", "nucl1643", "Ed5", "SCCS117"}
JA = {"AFG": "アフガニスタン", "ALB": "アルバニア", "ARE": "アラブ首長国連邦", "BGD": "バングラデシュ", "CHE": "スイス",
      "COD": "コンゴ民主共和国", "CYP": "キプロス", "CZE": "チェコ", "DJI": "ジブチ", "DOM": "ドミニカ共和国",
      "EGY": "エジプト", "ETH": "エチオピア", "HKG": "香港", "HUN": "ハンガリー", "KOR": "韓国", "LSO": "レソト",
      "MMR": "ミャンマー", "MNG": "モンゴル", "NER": "ニジェール", "PRK": "北朝鮮", "PRT": "ポルトガル", "QAT": "カタール",
      "SAU": "サウジアラビア", "SGP": "シンガポール", "SOM": "ソマリア", "SWZ": "エスワティニ", "TJK": "タジキスタン",
      "TLS": "東ティモール", "VNM": "ベトナム", "ZAF": "南アフリカ", "CHN": "中国", "TWN": "台湾", "IND": "インド",
      "RUS": "ロシア", "PHL": "フィリピン", "USA": "アメリカ", "IN": "インド", "TW": "台湾", "RU": "ロシア",
      "PH": "フィリピン", "KR": "韓国", "CN": "中国", "MEX": "メキシコ", "Democratic Republic of the Congo": "コンゴ民主共和国",
      "China, Hong Kong SAR": "香港", "Mongolia": "モンゴル", "Dominican Republic": "ドミニカ共和国"}
JA.update({j: "日本" for j in JAPAN})
CATEG_DATA = {"WALS", "Grambank", "Ethnographic Atlas", "SCCS"}
COUNTRY_JA = {"AL": "アルバニア", "BO": "ボリビア", "BR": "ブラジル", "CA": "カナダ", "CM": "カメルーン", "DZ": "アルジェリア",
              "ER": "エリトリア", "GN": "ギニア", "ID": "インドネシア", "IE": "アイルランド", "LR": "リベリア",
              "LT": "リトアニア", "LV": "ラトビア", "MX": "メキシコ", "MY": "マレーシア", "PG": "パプアニューギニア",
              "PK": "パキスタン", "RU": "ロシア", "SB": "ソロモン諸島", "SD": "スーダン", "SL": "シエラレオネ", "US": "米国"}
# WALSに国の記録がない単位は、データの座標(緯度, 経度)から国を決めた
COUNTRY_BY_COORD = {"Cc9": "DZ", "SCCS41": "DZ", "Ea13": "PK", "Na1": "US", "Nb14": "CA", "ch23": "LT", "tosk1239": "AL"}


def unit_countries(wals, grambank, societies):
    """言語・社会のコード → WALSの国コードのリスト。wals: WALSのlanguages.csv、grambank: Grambankの
    languages.csv(IDがGlottocode)、societies: D-PLACEのsocieties.csv を縦に並べたもの。"""
    by_glotto = {}
    for _, r in wals.dropna(subset=["Glottocode", "Country_ID"]).iterrows():
        by_glotto.setdefault(r.Glottocode, str(r.Country_ID).split())
    out = {r.ID: str(r.Country_ID).split() for _, r in wals.dropna(subset=["Country_ID"]).iterrows()}
    out.update({g: by_glotto[g] for g in grambank.ID if g in by_glotto})
    out.update({r.ID: by_glotto[r.Glottocode] for _, r in societies.iterrows() if r.Glottocode in by_glotto})
    out.update({k: [v] for k, v in COUNTRY_BY_COORD.items()})
    return out


def country_label(codes):
    """国コードのリスト → 「国名」か「国名など」。日本語名のない国が先頭なら空。"""
    if not codes or codes[0] not in COUNTRY_JA:
        return ""
    return COUNTRY_JA[codes[0]] + ("など" if len(codes) > 1 else "")


def parse_units(s):
    """"名前 (コード)、名前 (コード)" → [(名前, コード)]。名前の中の括弧は残す。"""
    return [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"(.+?) \(([^()]+)\)(?:、|$)", s)]


def label(units):
    """表示名。同点の1位が複数なら「先頭 ほかn」。"""
    name, code = units[0]
    out = JA.get(code, name)
    return out + (f" ほか{len(units) - 1}" if len(units) > 1 else "")


def text_width(label):
    """文字の幅の見積もり(全角は1、半角は0.55)。"""
    return sum(1.0 if ord(ch) > 255 else 0.55 for ch in label)


def wrap_label(label, width=64.0, size=12.5, one_line_min=10.0, smallest=8.0):
    """マスの幅(ポイント)に収まる (表示する文字列, 文字の大きさ)。1行で one_line_min 以上の大きさに収まれば1行、
    収まらなければ2行に折り返す。半角の名前は真ん中に近い空白で、全角の名前は「共和国」「連邦」の前か真ん中で区切る。"""
    one = min(size, width / text_width(label))
    if one >= one_line_min:
        return label, one
    if " " in label:
        cut = min((k for k, ch in enumerate(label) if ch == " "), key=lambda k: abs(k - len(label) / 2))
        lines = [label[:cut], label[cut + 1:]]
    else:
        tail = next((t for t in ("共和国", "連邦") if label.endswith(t) and len(label) > len(t)), None)
        cut = len(label) - len(tail) if tail else (len(label) + 1) // 2
        lines = [label[:cut], label[cut:]]
    return "\n".join(lines), max(smallest, min(size, width / max(text_width(x) for x in lines)))


def japan_rank(g):
    """1つのデータの平均順位の表で、日本と同じか小さい総合点の単位の数(本文・図1の順位と同じ数え方)。日本がなければ None。"""
    j = g[g["単位"].isin(JAPAN)]
    if not len(j):
        return None
    return int(at_least(-g["総合点"], -j["総合点"].iloc[0]).sum())


def main():
    cells = pd.read_csv("results/ranking_cells.csv")
    R = pd.read_csv("results/ranking.csv")
    soc = pd.concat([pd.read_csv(f"data/dplace/dplace-dataset-{k}-main/cldf/societies.csv") for k in ("ea", "sccs")])
    ctry = unit_countries(pd.read_csv("data/wals/wals-master/cldf/languages.csv"),
                          pd.read_csv("data/grambank/grambank-1.0.3/cldf/languages.csv"), soc)
    nr, nc = len(DATA), len(COLS)
    ink, sub, blue = "#191919", "#666666", "#1757ac"
    fig, ax = plt.subplots(figsize=(15, 10.5), dpi=150)
    for i, (d, field) in enumerate(DATA):
        y = nr - 1 - i
        g = cells[cells["データ"] == d]
        got = {}
        for _, x in g.iterrows():
            got[COL[x["方法"]]] = x
        for j in range(nc):
            if j not in got:
                ax.add_patch(Rectangle((j + 0.04, y + 0.06), 0.92, 0.88, color="white", ec="#e4e4e4", lw=0.8))
                if (d, COLS[j]) in NA:
                    ax.text(j + 0.5, y + 0.5, "−", ha="center", va="center", fontsize=10, color="#999999")
                continue
            x = got[j]
            u = parse_units(x["1位"])
            jp = any(c in JAPAN for _, c in u)
            fc, tc = (blue, "white") if jp else ("#f4f4f4", ink)
            ax.add_patch(Rectangle((j + 0.04, y + 0.06), 0.92, 0.88, color=fc, lw=0))
            lb = label(u)
            txt, fs = wrap_label(lb)
            cl = country_label(ctry.get(u[0][1], [])) if d in CATEG_DATA and not jp else ""
            ax.text(j + 0.5, y + (0.5 if not cl else 0.64 if "\n" in txt else 0.6), txt, ha="center", va="center", fontsize=min(fs, 11.0) if cl and "\n" in txt else fs,
                    color=tc, fontweight="bold", linespacing=1.0 if cl else 1.1)
            if cl:
                ax.text(j + 0.5, y + (0.18 if "\n" in txt else 0.22), cl, ha="center", va="center", fontsize=min(9.0, 64.0 / text_width(cl)),
                        color=sub)
        top = R[R["データ"] == d].head(3)
        for k, (_, t) in enumerate(top.iterrows()):
            nm = JA.get(t["単位"], t["名前"])
            cl = country_label(ctry.get(t["単位"], [])) if d in CATEG_DATA else ""
            nm += f"({cl})" if cl else ""
            jp = t["単位"] in JAPAN
            ax.text(nc + 0.25, y + 0.8 - 0.3 * k, f"{k + 1}. {nm}", ha="left", va="center", fontsize=9.5 if cl else 10.5,
                    color="white" if jp else ink, fontweight="bold" if jp else "normal",
                    bbox=dict(boxstyle="round,pad=0.25", fc=blue, ec="none") if jp else None)
        jr = japan_rank(R[R["データ"] == d])
        if jr and jr > 3:
            ax.text(nc + 2.5, y + 0.5, f"日本 {jr}位\n/{len(R[R['データ'] == d])}", ha="left",
                    va="center", fontsize=11, color=blue, fontweight="bold", linespacing=1.1)
        ax.text(-0.12, y + 0.62, d, ha="right", va="center", fontsize=12, color=ink)
        ax.text(-0.12, y + 0.3, field, ha="right", va="center", fontsize=10, color=sub)
    j0 = 0
    for h, ms in MEAN:
        ax.text(j0 + len(ms) / 2, nr + 1.55, h, ha="center", va="center", fontsize=9.5, color=ink, fontweight="bold")
        ax.plot([j0 + 0.08, j0 + len(ms) - 0.08], [nr + 1.05] * 2, color=sub, lw=1)
        for k, m in enumerate(ms):
            ax.text(j0 + k + 0.5, nr + 0.5, m, ha="center", va="center", fontsize=10, color=ink)
        if j0 > 0:
            ax.plot([j0, j0], [0, nr + 1.0], color="#999999", lw=1)
        j0 += len(ms)
    ax.plot([nc, nc], [0, nr + 1.0], color="#999999", lw=1)
    ax.text(nc + 1.75, nr + 1.55, "全ての方法の\n平均順位", ha="center", va="center", fontsize=10.5, color=ink, fontweight="bold")
    ax.plot([nc + 0.08, nc + 3.42], [nr + 1.05] * 2, color=sub, lw=1)
    ax.text(nc + 1.75, nr + 0.5, "上位3", ha="center", va="center", fontsize=10, color=ink)
    draw_groups(ax, -2.55, nc + 3.5)
    ax.set_xlim(-2.85, nc + 3.6)
    ax.set_ylim(-0.3, nr + 2.1)
    ax.axis("off")
    fig.text(0.02, 0.985, "各データ×方法で最も外れている単位(1位)と、平均順位の上位3", fontsize=15, color=ink, va="top")
    fig.text(0.02, 0.957, "青は日本が1位のマス(日本の順位は図1)。平均順位は各方法での順位(単位の数で割ったもの)の平均"
             "(全ての方法に値のある単位だけ)。「ほかn」は同点の1位がほかにn件。−は図1と同じ。\n"
             "言語・民族誌の単位の国は、WALSの記録による(記録がなければデータの座標から)。「など」は複数の国にまたがるもの",
             fontsize=10.5, color=sub, va="top")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.915, bottom=0.01)
    fig.savefig("results/figs/top_units.png")


if __name__ == "__main__":
    main()
