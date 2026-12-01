"""図1と、各マスの1位の図で共通の表の枠。"""
FIELD = {"WDI": "経済・社会", "V-Dem": "政治制度", "FAO": "食", "統合A": "国単位5データ", "統合B": "統合A+WVS第7波",
         "WALS": "文法", "Grambank": "文法", "WVS第7波": "価値観", "ISSP 2021": "価値観", "ISSP 2022": "価値観",
         "GPS": "経済的な選好", "Ethnographic Atlas": "民族誌", "SCCS": "民族誌"}
# 統合Bは価値観を含むが、上位の理由は主に比べる国にある(分析Y)ので国に入れる。価値観・選好は国の住民への現代の調査、
# 民族誌は20世紀半ばまでの社会の記録で、種類が違うので分ける
GROUPS = [("国", ["WDI", "V-Dem", "FAO", "統合A", "統合B"]), ("言語", ["WALS", "Grambank"]),
          ("価値観・選好", ["WVS第7波", "ISSP 2021", "ISSP 2022", "GPS"]), ("民族誌", ["Ethnographic Atlas", "SCCS"])]
DATA = [(d, FIELD[d]) for _, ds in GROUPS for d in ds]


def draw_groups(ax, x, x_end):
    """行の左にジャンルの名前を縦に書き、ジャンルの間に区切りの線を引く(行は上から DATA の順、高さ1)。"""
    nr, top = len(DATA), 0
    for k, (name, ds) in enumerate(GROUPS):
        y0, y1 = nr - top - len(ds), nr - top
        ax.plot([x + 0.15, x + 0.15], [y0 + 0.1, y1 - 0.1], color="#888888", lw=1.5)
        ax.text(x, (y0 + y1) / 2, name, rotation=90, ha="center", va="center", fontsize=11, color="#191919",
                fontweight="bold")
        if k:
            ax.plot([x, x_end], [y1, y1], color="#555555", lw=1.2)
        top += len(ds)


MEAN = [("① 極端な値や珍しい値を\n持つ指標の割合", ["1位・\n最下位の割合", "上下の数%に\n入る割合", "値の\n珍しさ"]),
        ("② 他国全体\nからの遠さ", ["他国との\n平均の隔たり", "PCA\n主成分空間", "マハラノビス\n距離"]),
        ("③ 他国と共通の傾向では\n説明できない組み合わせ", ["PCA\n直交距離", "カーネルPCA\n再構成誤差"]),
        ("④ 指標の値が近い\n国の少なさ", ["LOF"])]
COLS = [m for _, ms in MEAN for m in ms]
# LiNGAMの列は、このデータでは向きの推定が信頼できないため外した(事前登録の「変更」の節)
C = dict(zip(["rec", "tail", "rare", "gst", "sd", "mah", "od", "kpca", "lof"], COLS))
# 原理的に計算できない組み合わせと、①とほぼ同じになる組み合わせ(分析U: Grambankの平均の不一致率)
NUMERIC = ["WDI", "V-Dem", "FAO", "WVS第7波", "ISSP 2021", "ISSP 2022", "GPS", "統合A", "統合B"]
CATEG = ["WALS", "Grambank", "Ethnographic Atlas", "SCCS"]
# 1位・最下位は「指標の数×2」枠しかなく、これが単位の数より少ないと大半の単位が0件で同点になる(GPS: 12枠、76か国)
FEW_IND = {"GPS"}
NA = {(d, C["rec"]) for d in FEW_IND} | {(d, C["rare"]) for d in NUMERIC} | {(d, C["gst"]) for d in ["WDI", "V-Dem", "FAO", "GPS", "統合A", "統合B", "Grambank"]}
NA |= {(d, C[m]) for d in CATEG for m in ["rec", "tail", "mah"]} | {("GPS", C["tail"])}
