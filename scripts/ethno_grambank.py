import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import rarity_scores

D = "data"


def report(label, out, target, V, names, extra=()):
    res = {}
    for col in ["score", "score_loo"]:
        s = out[col]
        k = int((s >= s[target]).sum())
        res[col] = k / len(s)
        print(f"[{label}] {col}: 単位の数={len(s)}, 日本の順位={k}, p={k / len(s):.3f}, 日本={s[target]:.3f}, 中央値={s.median():.3f}")
        for e in extra:
            if e in s.index:
                print(f"    {e}: 順位={int((s >= s[e]).sum())}")
    j = V[V.unit == target].sort_values("freq").head(10)
    print("  日本の値が珍しい変数:")
    for _, x in j.iterrows():
        print(f"    {names.get(x['var'], x['var'])[:70]} = {str(x.value)[:50]}  頻度={x.freq:.3f}")
    return res


def dplace(name, target, min_soc_frac, min_var_n, drop_cont=False, states_only=False):
    p = f"{D}/dplace/{name}/cldf"
    soc = pd.read_csv(f"{p}/societies.csv").set_index("ID")
    dat = pd.read_csv(f"{p}/data.csv", low_memory=False)
    var = pd.read_csv(f"{p}/variables.csv").set_index("ID").Name
    vt = pd.read_csv(f"{p}/variables.csv").set_index("ID").type
    dat = dat[~dat.Code_ID.fillna("").str.endswith("-NA")]
    if drop_cont:
        dat = dat[dat.Var_ID.map(vt) != "Continuous"]
    if states_only:
        st = dat.Soc_ID[dat.Code_ID.isin(["EA033-4", "EA033-5"])]
        dat = dat[dat.Soc_ID.isin(st)]
    dat = dat.drop_duplicates(["Soc_ID", "Var_ID"])
    dat["value"] = dat.Code_ID.fillna(dat.Value.astype(str))
    nvar = dat.groupby("Var_ID").Soc_ID.nunique()
    keep = set(dat.Var_ID[dat.Soc_ID == target]) & set(nvar.index[nvar >= min_var_n])
    dat = dat[dat.Var_ID.isin(keep)]
    cov = dat.groupby("Soc_ID").size()
    dat = dat[dat.Soc_ID.isin(cov.index[cov >= min_soc_frac * len(keep)])]
    V = pd.DataFrame({"unit": dat.Soc_ID, "var": dat.Var_ID, "value": dat.value,
                      "group": soc.region.reindex(dat.Soc_ID).values})
    print(f"{name}: 変数={len(keep)}, 社会={V.unit.nunique()}")
    out, W = rarity_scores(V)
    return out, W, var.to_dict()


r = {}
out, W, nm = dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1)
r["I1 EA"] = report("EA", out, "Ed5", W, nm, extra=["Ec7", "Ed7"])
out.to_csv("results/ea_scores.csv")
out, W, nm = dplace("dplace-dataset-sccs-main", "SCCS117", 0.5, 100)
from analysis_utils import save_unit_scores
save_unit_scores("SCCS", "値の珍しさ", out["score"])
r["I2 SCCS"] = report("SCCS", out, "SCCS117", W, nm, extra=["SCCS118"])

g = f"{D}/grambank/grambank-1.0.3/cldf"
L = pd.read_csv(f"{g}/languages.csv").set_index("ID")
L["grp"] = L.Family_level_ID.fillna(pd.Series(L.index, index=L.index))
v = pd.read_csv(f"{g}/values.csv")
v = v[v.Value != "?"]
V = pd.DataFrame({"unit": v.Language_ID, "var": v.Parameter_ID, "value": v.Value,
                  "group": L.grp.reindex(v.Language_ID).values})
n = V.groupby("unit").size()
V = V[V.unit.isin(n.index[n >= 150])]
P = pd.read_csv(f"{g}/parameters.csv").set_index("ID").Name.to_dict()
out, W = rarity_scores(V)
out.to_csv("results/grambank_scores.csv")
r["I3 Grambank"] = report("Grambank", out, "nucl1643", W, P, extra=["kore1280", "ainu1240"])

print("--- 頑健性: 連続変数を除く")
out, W, nm = dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1, drop_cont=True)
report("EA 連続変数なし", out, "Ed5", W, nm, extra=["Ec7", "Ed7"])
out, W, nm = dplace("dplace-dataset-sccs-main", "SCCS117", 0.5, 100, drop_cont=True)
report("SCCS 連続変数なし", out, "SCCS117", W, nm, extra=["SCCS118"])
print("--- 探索的: 国家(EA033が3段階以上)だけで比べる")
out, W, nm = dplace("dplace-dataset-ea-main", "Ed5", 0.7, 1, drop_cont=True, states_only=True)
report("EA 国家のみ", out, "Ed5", W, nm, extra=["Ed7"])
out.to_csv("results/ea_states_scores.csv")
soc = pd.read_csv(f"{D}/dplace/dplace-dataset-ea-main/cldf/societies.csv").set_index("ID").Name
print("  国家のみで珍しい上位10:", ", ".join(f"{soc[i]}" for i in out.score.sort_values(ascending=False).index[:10]))

ps = [x["score"] for x in r.values()]
print("Holm補正(score):", dict(zip(r, multipletests(ps, method="holm")[1].round(3))))
