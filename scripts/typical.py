"""文法・民族誌のデータで、どの特徴でも珍しい値を持たない(平均的な)言語・社会を探す(探索的)。"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))


def rare_records(M, frac=None):
    """M: 単位×特徴(カテゴリ、欠測はNaN)。単位ごとの「珍しい値を持った特徴の割合」。
    frac=None: 特徴ごとに持つ単位が最も少ない値を記録とし、c 単位が持つなら各単位に 1/c 件
    (国の1位・最下位で同点を 1/k ずつ分けるのと同じ扱い)。
    frac=x: 値を持つ単位の割合が x 未満なら、その値を持つ単位に1件。
    全ての値が同じ数の特徴は、珍しい値がないので数えない。"""
    rec = pd.Series(0.0, index=M.index)
    seen = pd.Series(0, index=M.index)
    for _, s in M.items():
        s = s.dropna()
        cnt = s.value_counts()
        if cnt.min() == cnt.max():
            continue
        seen[s.index] += 1
        c = s.map(cnt)
        if frac is None:
            hit = c == cnt.min()
            rec[s.index[hit]] += 1 / cnt.min()
        else:
            rec[s.index[c < frac * len(s)]] += 1
    return (rec / seen).where(seen > 0)


JAPAN = {"WALS": "jpn", "Grambank": "nucl1643", "Ethnographic Atlas": "Ed5", "SCCS": "SCCS117"}


def main():
    import cat_outlier as U
    from ranking import names
    nm = names()
    loads = {"WALS": U.wals, "Grambank": U.grambank,
             "Ethnographic Atlas": lambda: U.dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1),
             "SCCS": lambda: U.dplace("dplace-dataset-sccs-main", "SCCS117", 0.5, 100)}
    out = []
    for name, load in loads.items():
        M = load()
        j = JAPAN[name]
        for label, frac in [("最も珍しい値", None), ("5%未満の値", 0.05)]:
            r = rare_records(M, frac).dropna().sort_values(kind="stable")
            zero = r.index[r == 0]
            print(f"== {name} [{label}] 単位 {len(r)}、特徴 {M.shape[1]}。0の単位 {len(zero)}。"
                  f"日本 {r[j]:.3f}(多い順 {int((r > r[j]).sum()) + 1}位)、中央値 {r.median():.3f}")
            print("   少ない順:", " / ".join(f"{nm.get(u, u)} {v:.3f}" for u, v in r.head(8).items()))
            out.append(pd.DataFrame({"データ": name, "定義": label, "名前": [nm.get(u, u) for u in r.index],
                                     "割合": r.values}, index=r.index.rename("単位")))
    pd.concat(out).to_csv("results/typical_categorical.csv")


if __name__ == "__main__":
    main()
