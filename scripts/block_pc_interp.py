import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import integrated as I

wdi_names = I.names
vdem = pd.read_csv("data/vdem/codebook.csv").set_index("tag")["name"].to_dict()
wvs = {k: (v.get("label") if isinstance(v, dict) else v) for k, v in json.load(open("results/wvs_codebook.json")).items()}


def label(col):
    blk, c = col.split(":", 1)
    if blk == "WDI":
        return wdi_names.get(c, c)
    if blk == "V-Dem":
        return vdem.get(c, c)
    if blk == "WVS":
        q = c.split("=")[0].split(":")[0]
        return f"{c} {wvs.get(q, '')}"
    return c


rows = []
for tier, blocks in I.TIERS.items():
    countries = I.COUNTRIES if tier == "A" else I.WVS_C
    Z, owner = I.build(blocks, countries)
    F = pd.read_csv(f"results/integrated_{tier}_blockscores.csv", index_col=0).loc[Z.index]
    gdp = np.log(I.BLOCKS["WDI"]["NY.GDP.PCAP.PP.KD"]).reindex(Z.index)
    print(f"==== 層{tier}")
    for b in blocks:
        cols = owner.index[owner == b]
        ev = PCA(n_components=1).fit(Z[cols].values).explained_variance_ratio_[0]
        r = Z[cols].corrwith(F[b]).sort_values()
        print(f"-- {b}: 第1主成分の寄与率 {ev:.2f}、1人あたりGDP(対数)との相関 {F[b].corr(gdp):+.2f}、日本の得点 {F.loc['JPN', b]:+.2f}(順位 {int((F[b] >= F.loc['JPN', b]).sum())}/{len(F)})")
        print("   正:", " / ".join(f"{label(c)[:60]}({r[c]:+.2f})" for c in r.index[::-1][:6]))
        print("   負:", " / ".join(f"{label(c)[:60]}({r[c]:+.2f})" for c in r.index[:6]))
        top = F[b].sort_values()
        print("   得点の低い国:", ", ".join(top.index[:5]), " 高い国:", ", ".join(top.index[::-1][:5]))
