import re
import unicodedata

import numpy as np
import pandas as pd

ABS_UNITS = {"current US$", "current LCU", "constant 2015 US$", "constant LCU", "BoP, current US$",
             "current international $", "constant 2021 international $", "Mt CO2e", "sq. km", "metric tons",
             "billion cubic meters", "hectares", "kWh", "million ton-km", "SIPRI trend indicator values",
             "current USD", "TEU: 20 foot equivalent units", "number", "cubic meters", "number of cases",
             "includes gold, current US$", "kt", "constant 2021 PPP $"}
PER = re.compile(r"per capita|per person|per worker|per employed", re.I)
NORM = re.compile(r"ratio|index|share|rate|proportion|months|per |gini", re.I)


def is_scale_free(name):
    m = re.findall(r"\(([^()]*)\)", name)
    u = m[-1] if m else ""
    if "= 100" in name or "base year varies" in name or u.startswith("LCU per"):
        return False
    if u in ABS_UNITS:
        return bool(PER.search(name))
    if not m:
        return bool(NORM.search(name))
    return True


def count_extremes(W, tail_frac):
    """W: 指標×国。最大・最小を記録として数え、k か国の同点なら各国に 1/k 件を分ける。"""
    rec = pd.Series(0.0, index=W.columns)
    tail = pd.Series(0.0, index=W.columns)
    for _, s in W.iterrows():
        s = s.dropna()
        if s.empty:
            continue
        for top in (s[s == s.max()].index, s[s == s.min()].index):
            rec[top] += 1 / len(top)
        rh = s.rank(ascending=False, method="max")
        rl = s.rank(method="max")
        k = tail_frac * len(s)
        tail[s.index[(rh <= k) | (rl <= k)]] += 1
    avail = W.notna().sum()
    return rec / avail, tail / avail


def two_sided_rank_p(s, target):
    s = s.dropna()
    rh = s.rank(ascending=False, method="max")[target]
    rl = s.rank(method="max")[target]
    return min(1.0, 2 * min(rh, rl) / len(s))


def gst_pair(p, q):
    """2集団の選択肢分布p, qから NeiのG_ST(等重み)。"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    hs = ((1 - (p ** 2).sum()) + (1 - (q ** 2).sum())) / 2
    m = (p + q) / 2
    ht = 1 - (m ** 2).sum()
    return 0.0 if ht <= 0 else (ht - hs) / ht


def gst_matrix(tab):
    """tab: 国×選択肢の割合。全ての国ペアのG_STを行列で返す(gst_pairのベクトル版)。"""
    P = np.asarray(tab, float)
    H = 1 - (P ** 2).sum(1)
    M = (P[:, None, :] + P[None, :, :]) / 2
    HT = 1 - (M ** 2).sum(2)
    HS = (H[:, None] + H[None, :]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        G = np.where(HT > 0, (HT - HS) / HT, 0.0)
    return pd.DataFrame(G, index=tab.index, columns=tab.index)


def one_sided_rank_p(s, target, high):
    """targetと同じかより極端な国の数・国の数・その割合(片側の順位p値)。"""
    s = s.dropna()
    x = s[target]
    k = int((s >= x).sum() if high else (s <= x).sum())
    return k, len(s), k / len(s)


def country_level_test(W, target, tail_frac=0.025, min_n=100, keep_frac=0.5):
    """W: 指標×国。targetに値があり、min_n国以上に値がある指標で、記録の割合を国どうしで比べる。
    返り値: 使った指標の行列と、{"record"/"tail": (順位, 国数, p, 国ごとの割合)}。"""
    W = W[W[target].notna() & (W.notna().sum(axis=1) >= min_n)]
    rec, tail = count_extremes(W, tail_frac)
    keep = W.notna().sum() >= keep_frac * len(W)
    out = {}
    for name, s in [("record", rec), ("tail", tail)]:
        s = s[keep]
        x = s[target]
        out[name] = (int((s > x).sum()) + 1, len(s), (s >= x).sum() / len(s), s.sort_values(ascending=False))
    return W, out


def exemplar_set(s):
    """CLDRのUnicodeSet表記(例: "[a b {ch} \\u0041 x-z]")を要素の集合にする。"""
    s = s.strip()[1:-1]
    toks, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
        elif ch == "{":
            j = s.index("}", i)
            toks.append(("str", s[i + 1:j]))
            i = j + 1
        elif ch == "\\" and s[i + 1:i + 2] == "u":
            toks.append(("chr", chr(int(s[i + 2:i + 6], 16))))
            i += 6
        elif ch == "\\":
            toks.append(("chr", s[i + 1]))
            i += 2
        elif ch == "-":
            toks.append(("range", "-"))
            i += 1
        else:
            toks.append(("chr", ch))
            i += 1
    out, k = set(), 0
    while k < len(toks):
        kind, v = toks[k]
        if kind == "chr" and k + 2 < len(toks) and toks[k + 1][0] == "range" and toks[k + 2][0] == "chr":
            out.update(chr(x) for x in range(ord(v), ord(toks[k + 2][1]) + 1))
            k += 3
        else:
            out.add(v)
            k += 1
    return out


def script_of(ch):
    # Unicodeの文字体系(Script)の代わりに名前の先頭の単語を使う。名前が体系と一致しないものはここで補正する。
    # 文字(一般カテゴリL*)以外(中黒「·」やゼロ幅結合子など)は、名前の先頭がMIDDLE・ZEROのように体系名に見えるので除く。
    # 修飾文字(ʰなど)はL*だが特定の体系に属さないので、名前で除く
    if not unicodedata.category(ch[0]).startswith("L"):
        return None
    name = unicodedata.name(ch[0])
    if name.startswith("MODIFIER"):
        return None
    first = name.split()[0]
    if first == "KATAKANA-HIRAGANA":
        return None
    return "HAN" if first in ("CJK", "IDEOGRAPHIC") else first


def rarity_scores(V, unit="unit", var="var", value="value", group="group"):
    """V: 1行=1つの(単位, 変数)の値。単位ごとに、グループの大きさの逆数で重み付けした値の頻度の−logを変数で平均する。
    score_loo は自分と同じグループの寄与を除いた頻度で計算する(自グループだけの値は頻度0になるので1e-3で下限を切る)。"""
    V = V[[unit, var, value, group]].dropna().copy()
    V["w"] = 1 / V.groupby([var, group])[unit].transform("size")
    tot = V.groupby(var).w.transform("sum")
    cnt = V.groupby([var, value]).w.transform("sum")
    own = V.groupby([var, group, value]).w.transform("sum")
    owng = V.groupby([var, group]).w.transform("sum")
    V["s"] = -np.log(cnt / tot)
    V["s_loo"] = -np.log(((cnt - own) / (tot - owng)).clip(lower=1e-3))
    V["freq"] = cnt / tot
    out = V.groupby(unit).agg(n=("s", "size"), score=("s", "mean"), score_loo=("s_loo", "mean"))
    return out, V
