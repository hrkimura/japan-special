"""続編のnote(note_identity.md)の本文に出す数値を、データと原典のテキストから作る。"""
import os
import re
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from issp_ni import PATH, rank_of, shares

NA = ["9", "0"]  # 無回答と「自国民ではない」
AGE_BINS = [(15, 39), (40, 59), (60, 120)]


def row(name, s, key):
    """国ごとの値 s について、key の値・順位(大きい順)・国の数・中央値・key 以外の最大の国と値。"""
    o = s.drop(key)
    r, n = rank_of(s, key)
    return {"項目": name, "日本": s[key], "順位": r, "国の数": n, "中央値": s.median(),
            "他国の最大": o.idxmax(), "他国の最大の値": o.max(), "他国の最小": o.idxmin(), "他国の最小の値": o.min()}


def ages(x):
    """「NN years」のような年齢のラベルを数値にする(数字のないものは欠測)。"""
    return pd.to_numeric(x.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def pew_q22d(lines):
    """Pew 2007 のトップラインの Q.22d の表(各行: 国名 時点-- 完全に賛成 だいたい賛成 だいたい反対 完全に反対 DK 合計)。
    2007年の値は必ず国名と同じ行にあるので、その行だけを読む。"""
    rows = []
    for ln in lines:
        m = re.match(r"^(\S.*?)\s{2,}Spring, 2007(.*)$", ln)
        n = [int(v) for v in re.findall(r"\d+", m.group(2))] if m else []
        if len(n) == 6:
            rows.append({"国": m.group(1).strip(), "完全に賛成": n[0], "賛成": n[0] + n[1]})
    return pd.DataFrame(rows).set_index("国")


def smith_table3(lines):
    """Smith & Jarkko (1998) 付録2 表3(国 名 5項目の平均点 合計)の行を読む。OCR の「4,3」は「4.3」に直す。"""
    out = {}
    for ln in lines:
        ln = re.sub(r"(\d),(\d)", r"\1.\2", ln.strip())
        m = re.match(r"^([A-Za-z .()]+?) (\d\.\d) (\d\.\d) (\d\.\d) (\d\.\d) (\d\.\d) (\d+\.\d)$", ln)
        if m:
            out[m.group(1)] = float(m.group(5))
    return pd.Series(out)


def main():
    r = pd.read_stata(PATH, iterator=True)
    vl = r.value_labels()
    agree = [v for v, m in vl.items() if v.startswith("V") and v[1:].isdigit()
             and m.get(1) == "Agree strongly" and m.get(2) == "Agree"]
    cols = sorted(set(agree) | {"V58", "V29", "V33"}, key=lambda v: int(v[1:]))
    d = pd.read_stata(PATH, columns=["V4", "AGE"] + cols, convert_categoricals=False).astype({c: str for c in cols})
    d["V4"] = d["V4"].map(lambda c: vl["V4"][c][:2])
    d["AGE"] = ages(pd.read_stata(PATH, columns=["AGE"])["AGE"])
    d["WEIGHT"] = pd.read_stata(PATH, columns=["WEIGHT"], convert_categoricals=False)["WEIGHT"]
    out = []
    pct = lambda v, hit, data=d: shares(data, v, hit, NA)
    out.append(row("V20 賛成", pct("V20", ["1", "2"]), "JP"))
    out.append(row("V20 強く賛成", pct("V20", ["1"]), "JP"))
    out.append(row("V20 反対", pct("V20", ["4", "5"]), "JP"))
    for lo, hi in AGE_BINS:
        out.append(row(f"V20 賛成 {lo}-{hi}歳", pct("V20", ["1", "2"], d[d["AGE"].between(lo, hi)]), "JP"))
    for v in ["V17", "V19", "V21", "V24"]:
        out.append(row(f"{v} 賛成", pct(v, ["1", "2"]), "JP"))
    for v in ["V58", "V29", "V33"]:
        out.append(row(f"{v} とても+まあ誇りに思う", pct(v, ["1", "2"]), "JP"))
    out.append(row("V58 とても誇りに思う", pct("V58", ["1"]), "JP"))
    P = pd.DataFrame({v: pct(v, ["1", "2"]) for v in agree})
    P = P.loc[:, P.notna().all()]  # 日本で聞いていない項目(EU)は除く
    out.append(row(f"賛否{P.shape[1]}項目の賛成の平均", P.mean(axis=1), "JP"))
    first = [v for v in P if rank_of(P[v], "JP")[0] == 1]
    last = [v for v in P if (P[v] < P[v]["JP"]).sum() == 0]
    out.append({"項目": "日本が1位の賛否の項目", "日本": len(first), "他国の最大": " ".join(first)})
    out.append({"項目": "日本が最下位の賛否の項目", "日本": len(last), "他国の最大": " ".join(last)})

    txt = subprocess.run(["pdftotext", "-layout", "papers/Pew_2007_global_attitudes_47nation.pdf", "-"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    i = next(k for k, ln in enumerate(txt) if "culture is superior to" in ln)
    j = next(k for k, ln in enumerate(txt) if "Our way of life needs to be protected" in ln)
    pew = pew_q22d(txt[i:j])
    out.append(row("Pew 2007 文化は優れている 賛成", pew["賛成"].astype(float), "Japan"))
    common = ["United States", "Britain", "France", "Germany", "Spain", "Sweden", "Czech Republic", "Russia",
              "Slovakia", "Turkey", "Israel", "India", "Japan", "South Korea", "Mexico", "South Africa"]
    out.append(row("Pew 2007 文化は優れている 賛成(ISSP 2013と共通の国)", pew.loc[common, "賛成"].astype(float), "Japan"))
    # スキャン版の PDF を tesseract(eng)で OCR したテキスト
    t3 = smith_table3(open("papers/Smith_Jarkko_1998_CNR19_ocr.txt").read().splitlines())
    out.append(row("Smith & Jarkko 1995 良い国だ(平均点)", t3, "Japan"))
    pd.DataFrame(out).round(1).to_csv("results/note_identity_numbers.csv", index=False)
    print(pd.DataFrame(out).round(1).to_string())


if __name__ == "__main__":
    main()
