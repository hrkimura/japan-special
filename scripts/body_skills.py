import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import two_sided_rank_p

rows = []


def add(dataset, ind, s, target):
    s = s.dropna()
    rows.append(dict(dataset=dataset, indicator=ind, N=len(s), JPN=s[target], median=s.median(),
                     rank_top=int(s.rank(ascending=False, method="max")[target]),
                     rank_bottom=int(s.rank(method="max")[target]),
                     top=s.idxmax(), bottom=s.idxmin(), p=two_sided_rank_p(s, target)))


b = pd.read_csv("data/ncdrisc/NCD_RisC_Nature_2026_BMI_age_standardised_country.csv")
b = b[b.Year == b.Year.max()]
ob, uw = "Prevalence of BMI>=30 kg/m² (obesity)", "Prevalence of BMI<18.5 kg/m² (underweight)"
for sex, g in b.groupby("Sex"):
    g = g.set_index("Country/Region/World")
    add(f"NCD-RisC {int(b.Year.max())}", f"肥満の割合 {sex}", g[ob], "Japan")
    add(f"NCD-RisC {int(b.Year.max())}", f"低体重の割合 {sex}", g[uw], "Japan")
h = pd.read_csv("data/ncdrisc/NCD_RisC_Lancet_2020_height_child_adolescent_country.csv")
h = h[(h["Age group"] == 19) & (h.Year == h.Year.max())]
for sex, g in h.groupby("Sex"):
    add(f"NCD-RisC 身長 {int(h.Year.max())}", f"19歳の平均身長 {sex}", g.set_index("Country")["Mean height"], "Japan")
p = pd.read_csv("data/piaac/piaac2023_country_means.csv", index_col=0)
for c in p.columns:
    add("PIAAC 2023", c, p[c], "Japan")

t = pd.DataFrame(rows)
t["q_BY_L"] = multipletests(t.p, method="fdr_by")[1]
prev = pd.concat([pd.read_csv("results/small_datasets_japan.csv").p, pd.read_csv("results/gps_japan.csv").p], ignore_index=True)
allp = pd.concat([prev, t.p], ignore_index=True)
t["q_BY_all"] = multipletests(allp, method="fdr_by")[1][-len(t):]
pd.set_option("display.width", 220)
print(t.round(3).to_string(index=False))
print(f"BY(全{len(allp)}指標)でq<0.05: {(t.q_BY_all < 0.05).sum()}")
t.to_csv("results/body_skills_japan.csv", index=False)
