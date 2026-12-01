import sys, numpy as np, pandas as pd
d=sys.argv[1]
L=pd.read_csv(f"{d}/languages.csv"); L=L[L.Genus.notna()&~L.ID.str.startswith(("family-","genus-"))]
V=pd.read_csv(f"{d}/values.csv").merge(L[["ID","Genus","Name","Family"]],left_on="Language_ID",right_on="ID",suffixes=("","_l"))
gsize=V.groupby(["Parameter_ID","Genus"]).Language_ID.transform("size")
V["w"]=1/gsize
tot=V.groupby("Parameter_ID").w.transform("sum")
cnt=V.groupby(["Parameter_ID","Value"]).w.transform("sum")
own=V.groupby(["Parameter_ID","Genus","Value"]).w.transform("sum")
owng=V.groupby(["Parameter_ID","Genus"]).w.transform("sum")
V["s"]=-np.log(cnt/tot)
V["s_loo"]=-np.log(((cnt-own)/(tot-owng)).clip(lower=1e-3))
g=V.groupby("Language_ID").agg(n=("s","size"),score=("s","mean"),score_loo=("s_loo","mean"),name=("Name","first"),fam=("Family","first"))
g=g[g.n>=60]
g.to_csv("results/wals_scores.csv")
for col in ["score","score_loo"]:
    r=g[col].rank(ascending=False)
    print(f"{col}: 言語数={len(g)}, 日本語の順位={int(r['jpn'])} (上位{r['jpn']/len(g)*100:.1f}%), 日本語={g.loc['jpn',col]:.3f}, 中央値={g[col].median():.3f}")
    print("  最も珍しい5言語:", ", ".join(f"{g.loc[i,'name']}" for i in g[col].sort_values(ascending=False).index[:5]))
print("日本語の特徴量数:", g.loc['jpn','n'])
P=pd.read_csv(f"{d}/parameters.csv").set_index("ID").Name
C=pd.read_csv(f"{d}/codes.csv").set_index("ID").Name
j=V[V.Language_ID=="jpn"].assign(freq=lambda x: np.exp(-x.s)).sort_values("freq")
print("日本語で最も珍しい値(属で重み付けした頻度):")
for _,x in j.head(8).iterrows(): print(f"  {P[x.Parameter_ID]} = {C.get(x.Code_ID,x.Value)}  頻度={x.freq:.3f}")
