import sys
import pandas as pd
f = sys.argv[1]
V = ["E018", "E012", "E069_01"]
parts = []
for ch in pd.read_csv(f, usecols=["S002VS", "COUNTRY_ALPHA", "S017"] + V, chunksize=100000, low_memory=False):
    parts.append(ch[ch.S002VS.isin([5, 6, 7])])
df = pd.concat(parts)
for var, code, high, lab in [("E018", 1, False, "H2 権威の尊重を良い"), ("E012", 1, False, "H3 戦う「はい」"), ("E069_01", 4, True, "H4 宗教団体を全く信頼しない")]:
    for w in [5, 6, 7]:
        d = df[(df.S002VS == w)]
        out = []
        for base in ["除く", "含む"]:
            x = d[d[var] >= 0] if base == "除く" else d[(d[var] >= 0) | d[var].isin([-1, -2])]
            s = (x.S017 * (x[var] == code)).groupby(x.COUNTRY_ALPHA).sum() / x.S017.groupby(x.COUNTRY_ALPHA).sum()
            s = s[x.groupby("COUNTRY_ALPHA")[var].apply(lambda v: (v >= 0).any())]
            k = (s >= s["JPN"]).sum() if high else (s <= s["JPN"]).sum()
            dkj = d[d.COUNTRY_ALPHA == "JPN"][var].isin([-1, -2]).mean()
            out.append(f"分からないを{base}: 日本{s['JPN']:.3f} {k}/{len(s)}")
        print(f"{lab} 第{w}波 (日本の分からない率{dkj:.2f}): " + " | ".join(out))
