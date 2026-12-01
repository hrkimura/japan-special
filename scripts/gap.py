import pandas as pd, numpy as np
d="data/wdi"
c=pd.read_csv(f"{d}/WDICountry.csv"); c=c[c.Region.notna()]
df=pd.read_csv(f"{d}/WDICSV.csv"); df=df[df["Country Code"].isin(set(c["Country Code"]))]
yrs=[str(y) for y in range(2015,2025)]
df=df.assign(v=df[yrs].ffill(axis=1).iloc[:,-1])
w=df.pivot(index="Indicator Code",columns="Country Code",values="v")
pop=w.loc["SP.POP.TOTL"]; w=w[pop.index[pop>=1e6]]
for ind in ["SP.POP.65UP.TO.ZS","SP.DYN.LE00.IN","SL.UEM.NEET.ZS","BN.GSR.FCAI.CD","FS.AST.CGOV.GD.ZS","BN.GSR.FCTY.CD","BX.KLT.DINV.CD.WD","BM.KLT.DINV.CD.WD","GC.DOD.TOTL.GD.ZS","VC.IHR.PSRC.P5","SP.DYN.TFRT.IN","EN.URB.LCTY","SP.POP.TOTL"]:
    if ind not in w.index: print("なし",ind); continue
    s=w.loc[ind].dropna()
    if "JPN" not in s: print("日本なし",ind); continue
    asc = s["JPN"] < s.median()
    s=s.sort_values(ascending=asc)
    med=s.median(); mad=1.4826*(s-med).abs().median()
    top=", ".join(f"{k}:{v:.3g}" for k,v in s.head(4).items())
    print(f"{ind} N={len(s)} JPN={s['JPN']:.3g} 順位={list(s.index).index('JPN')+1} robust_z={(s['JPN']-med)/mad:.1f} | {top}")
