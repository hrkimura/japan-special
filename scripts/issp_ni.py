"""ISSP 2013 国民意識III(ZA5950)で、自国を他より良いと思う割合などの日本の順位を見る(探索的)。"""
import pandas as pd

PATH = "data/issp/ZA5950_v2-0-0.dta"
ITEMS = {  # 変数 → (表示名, 数える選択肢)
    "V20": ("自国は他の多くの国より良い国だ", ["Agree strongly", "Agree"]),
    "V19": ("他国の人がもっと自国民のようなら世界は良くなる", ["Agree strongly", "Agree"]),
    "V17": ("他のどの国より自国の市民でいたい", ["Agree strongly", "Agree"]),
    "V58": ("自国民であることをとても誇りに思う", ["Very proud"]),
}


def shares(d, var, hit, drop, cty="V4", w="WEIGHT"):
    """国ごとに、var が hit に入る人の重み付きの割合(%)。drop の回答は分母から除く。"""
    x = d[[cty, var, w]].dropna(subset=[var])
    x = x[~x[var].astype(str).isin(drop)]
    wt = x[w].astype(float)
    y = x[var].astype(str).isin(hit) * wt
    return (y.groupby(x[cty], observed=True).sum() / wt.groupby(x[cty], observed=True).sum() * 100)


def rank_of(s, key):
    """key の順位(大きい順、同点は上の順位)と単位の数。"""
    return int((s > s[key]).sum()) + 1, len(s)


def main():
    d = pd.read_stata(PATH, columns=["V4"] + list(ITEMS))
    # WEIGHT は 1.0 に「No weighting」の値ラベルが付いていて、ラベルを訳すと数値に戻せない
    d["WEIGHT"] = pd.read_stata(PATH, columns=["WEIGHT"], convert_categoricals=False)["WEIGHT"]
    d["V4"] = d["V4"].astype(str).str.split("-").str[1]
    base = ["No answer", "I am not [Country Nationality]"]
    rows = {}
    for v, (name, hit) in ITEMS.items():
        for label, drop in [("分からないを含む", base), ("分からないを除く", base + ["Can't choose"])]:
            s = shares(d, v, hit, drop)
            r, n = rank_of(s, "Japan")
            print(f"{name} [{label}] 日本 {s['Japan']:.0f}% {r}/{n}位 中央値 {s.median():.0f}%")
            rows[(name, label)] = s
        if v in ("V20", "V19"):
            s = shares(d, v, ["Agree strongly"], base)
            print(f"   強く賛成 日本 {s['Japan']:.0f}% {rank_of(s, 'Japan')[0]}位")
            dk = shares(d, v, ["Can't choose"], base)
            print(f"   分からない 日本 {dk['Japan']:.0f}% {rank_of(dk, 'Japan')[0]}位 中央値 {dk.median():.0f}%")
        s = rows[(name, "分からないを含む")].sort_values(ascending=False)
        print("   ", " ".join(f"{k}{v:.0f}" for k, v in s.items()))
    pd.DataFrame(rows).round(1).to_csv("results/issp2013_national_identity.csv")


if __name__ == "__main__":
    main()
